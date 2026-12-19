"""CPU-only validation tuning of saved ranker/BM25/dense result lists.

No model loading, training, review encoding or external API calls. Only ID,
gold-label and ranking information is used; review text is never printed.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.data import read_json, sha256_file, write_json
from src.evaluation import write_predictions
from src.ranking import read_candidates


def configurations():
    # First entry preserves the existing ranker; ties retain this simpler result.
    result = [{"ranker_weight": 1., "bm25_weight": 0., "dense_weight": 0., "rrf_constant": 60.}]
    for constant in (10., 30., 60.):
        for ranker_weight in (.95, .9, .8, .65, .5):
            for lexical_share in (0., .5, 1.):
                remaining = 1. - ranker_weight
                result.append({"ranker_weight": ranker_weight,
                               "bm25_weight": remaining * lexical_share,
                               "dense_weight": remaining * (1. - lexical_share),
                               "rrf_constant": constant})
    return result


def pack_rankings(lists, item_index, ranker_depth):
    if len(lists) != 3 or len({len(rows) for rows in lists}) != 1:
        raise ValueError("Need aligned ranker, BM25 and dense ranking lists")
    records = []
    for query_position in range(len(lists[0])):
        union = {}
        for method in range(3):
            ranking = lists[method][query_position]
            if method == 0:
                ranking = ranking[:ranker_depth]
            if len(set(ranking)) != len(ranking):
                raise ValueError("Duplicate candidate product")
            for rank, item in enumerate(ranking, 1):
                position = item_index[item]
                union.setdefault(position, [0, 0, 0])[method] = rank
        if len(union) < 10:
            raise ValueError("Fewer than ten distinct candidates")
        records.append(sorted(union.items()))
    width = max(len(row) for row in records)
    items = np.full((len(records), width), -1, dtype=np.int32)
    ranks = np.zeros((len(records), width, 3), dtype=np.int32)
    for q, row in enumerate(records):
        for j, (item_position, method_ranks) in enumerate(row):
            items[q, j], ranks[q, j] = item_position, method_ranks
    return items, ranks


def scores_for(items, ranks, config):
    weights = np.array([config["ranker_weight"], config["bm25_weight"], config["dense_weight"]], dtype=np.float64)
    reciprocal = np.where(ranks > 0, 1. / (config["rrf_constant"] + ranks), 0.)
    scores = np.sum(reciprocal * weights, axis=2)
    scores[items < 0] = -np.inf
    return scores


def recall_from_scores(items, scores, gold_positions):
    matching = items == np.asarray(gold_positions)[:, None]
    present = matching.any(axis=1)
    gold_column = matching.argmax(axis=1)
    gold_score = scores[np.arange(len(scores)), gold_column]
    # Columns follow catalog order; this is also the deterministic tie-break.
    outrank = ((scores > gold_score[:, None]) |
               ((scores == gold_score[:, None]) & (np.arange(items.shape[1])[None, :] < gold_column[:, None])))
    rank = ((items >= 0) & outrank).sum(axis=1)
    return float(np.mean(present & (rank < 10)))


def top_predictions(items, scores, catalog_item_ids):
    result = []
    for row_items, row_scores in zip(items, scores):
        # Stable sorting retains catalog order for equal scores.
        chosen = np.argsort(-row_scores, kind="stable")[:10]
        if np.any(row_items[chosen] < 0):
            raise ValueError("Insufficient valid candidates after fusion")
        result.append([catalog_item_ids[i] for i in row_items[chosen]])
    return result


def candidate_query_ids(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        next(reader)
        result = [row[0] for row in reader]
    if len(result) != len(set(result)):
        raise ValueError("Duplicate query IDs in baseline candidates")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--bm25-run", type=Path, default=Path("artifacts/bm25_baseline"))
    p.add_argument("--dense-run", type=Path, default=Path("artifacts/dense_baseline"))
    p.add_argument("--ranker-run", type=Path, default=Path("artifacts/ranker_baseline"))
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/fusion_tuned"))
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--min-gain", type=float, default=.002, help="Validation gain reported as meeting the target (.002 = 0.2 points); the CSV is always written")
    return p


def run(args):
    started = time.perf_counter()
    if args.min_gain < 0:
        raise ValueError("min-gain must be nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a new/empty output directory")
    folders = [args.ranker_run, args.bm25_run, args.dense_run]
    manifests = [read_json(folder / "run.json") for folder in folders]
    prepared = read_json(args.ranking_data / "manifest.json")
    source_hashes = prepared["signature"]["data_sha256"]
    for filename, digest in source_hashes.items():
        if sha256_file(args.data_dir / filename) != digest:
            raise ValueError("Source data fingerprint mismatch")
    if any(record.get("status") != "completed" for record in manifests) or prepared["status"] != "completed":
        raise ValueError("All baseline/ranking runs must be complete")
    for record in manifests[1:]:
        if record["data_sha256"] != source_hashes or record.get("partial_validation"):
            raise ValueError("Baseline data/split differs or validation is partial")
    if manifests[0]["training_signature"]["prepared_sha256"] != sha256_file(args.ranking_data / "manifest.json"):
        raise ValueError("Ranker uses different preparation artifacts")
    split = read_json(args.ranking_data / "split.json")
    for folder in folders[1:]:
        if read_json(folder / "split.json") != split:
            raise ValueError("Baseline validation splits differ")
    valid_ids = split["validation_query_ids"]
    catalog = read_json(args.data_dir / "catalog.json")
    item_ids = [row["item_id"] for row in catalog]
    item_index = {item: i for i, item in enumerate(item_ids)}
    if len(item_index) != len(item_ids):
        raise ValueError("Catalog IDs are not unique")
    # This local projection uses labels only. No review content is used by fusion.
    gold = {row["query_id"]: row["item_id"] for row in read_json(args.data_dir / "train_gold.json")}
    gold_positions = [item_index[gold[qid]] for qid in valid_ids]

    def read_sources(kind, query_ids):
        result = []
        for folder, record in zip(folders, manifests):
            filename = f"{kind}_candidates.csv"
            path = folder / filename
            if sha256_file(path) != record["output_sha256"][filename]:
                raise ValueError("Saved prediction checksum mismatch")
            result.append(read_candidates(path, query_ids, set(item_ids)))
        return result

    depth = prepared["signature"]["rerank_k"]
    lists = read_sources("validation", valid_ids)
    items, ranks = pack_rankings(lists, item_index, depth)
    trials, best_config, best_score = [], None, -1.
    for config in configurations():
        score = recall_from_scores(items, scores_for(items, ranks, config), gold_positions)
        trials.append({**config, "validation_recall_at_10": score})
        if score > best_score + 1e-12:
            best_score, best_config = score, config
    baseline = trials[0]["validation_recall_at_10"]
    recorded_baseline = manifests[0]["metrics"]["recall@10"]
    if abs(baseline - recorded_baseline) > 1e-10:
        raise ValueError("Ranker baseline score does not reproduce its recorded validation metric")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "validation_search.json", trials)
    meets_min_gain = best_score > baseline + 1e-12 and best_score - baseline >= args.min_gain - 1e-12
    summary = {"status": "completed", "method": "validation_tuned_rank_fusion", "config": vars(args).copy(),
               "baseline_validation_recall_at_10": baseline, "best_validation_recall_at_10": best_score,
               "validation_gain": best_score - baseline, "selected_weights": best_config,
               "trials": len(trials), "queries": len(valid_ids), "ranker_depth": depth,
               "submission_created": True, "meets_min_gain": meets_min_gain, "kaggle_recall_at_10": None,
               "selection": "Full held-out validation Recall@10; Kaggle/test labels not used. This is a tuning score, not an independent estimate.",
               "source_run_sha256": [sha256_file(folder / "run.json") for folder in folders],
               "source_code_sha256": sha256_file(Path(__file__)), "data_sha256": source_hashes}
    summary["config"] = {key: str(value) if isinstance(value, Path) else value for key, value in summary["config"].items()}
    print(f"Ranker local validation: {baseline:.6f}", flush=True)
    print(f"Best fusion local validation: {best_score:.6f} (gain {best_score - baseline:+.6f})", flush=True)
    print(f"Configurations checked: {len(trials)}; selected: {best_config}", flush=True)
    if not meets_min_gain:
        print(f"Warning: validation gain is below {args.min_gain}; writing the selected configuration anyway.", flush=True)
    selected = top_predictions(items, scores_for(items, ranks, best_config), item_ids)
    write_predictions(args.output_dir / "validation_top10.csv", valid_ids, selected, set(item_ids), 10)
    test_ids = candidate_query_ids(args.bm25_run / "test_candidates.csv")
    test_lists = read_sources("test", test_ids)
    predictions = []
    for start in range(0, len(test_ids), 256):
        batch_lists = [rows[start:start + 256] for rows in test_lists]
        batch_items, batch_ranks = pack_rankings(batch_lists, item_index, depth)
        predictions.extend(top_predictions(batch_items, scores_for(batch_items, batch_ranks, best_config), item_ids))
    filename = f"{args.student_id}_final.csv"
    write_predictions(args.output_dir / filename, test_ids, predictions, set(item_ids), 10)
    summary["submission_file"] = filename
    summary["submission_sha256"] = sha256_file(args.output_dir / filename)
    print(f"Validated submission: {args.output_dir / filename} (not uploaded to Kaggle)", flush=True)
    summary["seconds"] = time.perf_counter() - started
    write_json(args.output_dir / "run.json", summary)
    return summary


if __name__ == "__main__":
    run(parser().parse_args())
