"""Validate new retrieval candidates with the existing ranker before test inference."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.cross_encoder import CrossEncoder, rerank
from src.data import load_project_data, read_json, select_queries, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import timed_progress
from src.evaluation import check_rankings, recall_at_k, write_predictions
from src.ranking import TokenStore, load_checkpoint, read_candidates
from src.reproducibility import seed_everything


def weighted_candidates(methods, weights, item_ids, top_k):
    catalog_order = {item: i for i, item in enumerate(item_ids)}
    results = []
    for position in range(len(methods[0])):
        scores = {}
        for lists, weight in zip(methods, weights):
            if not weight:
                continue
            for rank, item in enumerate(lists[position], 1):
                scores[item] = scores.get(item, 0.) + weight / (60 + rank)
        if len(scores) < top_k:
            raise ValueError("Candidate union is smaller than the requested pool")
        results.append(sorted(scores, key=lambda item: (-scores[item], catalog_order[item]))[:top_k])
    return results


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--new-dense-run", type=Path, default=Path("artifacts/dense_supervised"))
    p.add_argument("--bm25-run", type=Path, default=Path("artifacts/bm25_baseline"))
    p.add_argument("--old-dense-run", type=Path, default=Path("artifacts/dense_baseline"))
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/ranker_training/best.pt"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/ranker_tokens"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/rerank_supervised"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--candidate-k", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--min-validation-recall", type=float, default=.492)
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def run(args, model_factory=None):
    seed_everything(42)
    if args.candidate_k < 10 or args.batch_size < 1:
        raise ValueError("Invalid candidate depth or batch size")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.device != "cuda" and args.precision == "fp16":
        raise ValueError("CPU tests require fp32")
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    prepared = read_json(args.ranking_data / "manifest.json")
    state = load_checkpoint(args.checkpoint)
    if (prepared["signature"]["data_sha256"] != data.fingerprints
            or state["signature"]["prepared_sha256"] != sha256_file(args.ranking_data / "manifest.json")):
        raise ValueError("Original ranker source data/preparation mismatch")
    folders = [args.bm25_run, args.old_dense_run, args.new_dense_run]
    sources = [read_json(folder / "run.json") for folder in folders]
    split = prepared["split"]
    for folder, info in zip(folders, sources):
        if info["status"] != "completed" or info["data_sha256"] != data.fingerprints:
            raise ValueError("Retrieval source data is incomplete or changed")
        if read_json(folder / "split.json") != split:
            raise ValueError("Retrieval validation split differs")
    if not sources[2].get("trained_on_project_labels"):
        raise ValueError("new-dense-run is not the trained retrieval experiment")
    effective_threshold = max(args.min_validation_recall, sources[2]["metrics"]["recall@10"])
    signature = {"checkpoint_sha256": sha256_file(args.checkpoint),
                 "sources": [sha256_file(folder / "run.json") for folder in folders],
                 "candidate_k": args.candidate_k, "precision": args.precision, "batch_size": args.batch_size,
                 "minimum_validation_recall": args.min_validation_recall, "student_id": args.student_id}
    manifest_path = args.output_dir / "run.json"
    old = None
    if manifest_path.exists():
        old = read_json(manifest_path)
        if not args.resume or old["signature"] != signature or old["status"] == "completed":
            raise ValueError("Use a new output directory or --resume for matching unfinished/validated results")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory must be new/empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    item_ids = [row["item_id"] for row in data.catalog]
    catalog_ids = set(item_ids)
    valid = select_queries(data.train, split["validation_query_ids"])
    qids = [row["query_id"] for row in valid]

    def read_sources(kind, identifiers):
        result = []
        for folder, info in zip(folders, sources):
            name = f"{kind}_candidates.csv"
            if sha256_file(folder / name) != info["output_sha256"][name]:
                raise ValueError("Candidate checksum mismatch")
            result.append(read_candidates(folder / name, identifiers, catalog_ids))
        return result

    if old and old.get("validation_complete"):
        info = old
        weights = info["selected_candidate_weights"]
        if sha256_file(args.output_dir / "validation_candidates.csv") != info["validation_sha256"]:
            raise ValueError("Saved validation predictions changed")
    else:
        valid_sources = read_sources("validation", qids)
        choices = [( .5, .5, 0.)]
        for new_weight in (.5, .75, 1.):
            for lexical_share in (0., .5, 1.):
                choices.append(((1 - new_weight) * lexical_share,
                                (1 - new_weight) * (1 - lexical_share), new_weight))
        best, weights, selected = -1., None, None
        search = []
        gold = {row["query_id"]: row["item_id"] for row in valid}
        for choice in choices:
            fused = weighted_candidates(valid_sources, choice, item_ids, args.candidate_k)
            metric = recall_at_k(gold, dict(zip(qids, fused)), (args.candidate_k,))[f"recall@{args.candidate_k}"]
            search.append({"weights_bm25_old_new": choice, "candidate_recall": metric})
            if metric > best:
                best, weights, selected = metric, choice, fused
        print(f"Best candidate Recall@{args.candidate_k}: {best:.6f}; weights BM25/old/new={weights}", flush=True)
        if best < .7:
            print("Candidate coverage is below 0.7; this pool cannot yield Recall@10=0.7 on validation.", flush=True)
        write_json(args.output_dir / "candidate_search.json", search)
        info = {"status": "running", "signature": signature, "candidate_recall": best,
                "selected_candidate_weights": weights, "training_signature": state["signature"],
                "kaggle_recall_at_10": None, "validation_complete": False}
        write_json(manifest_path, info)
        tokens = TokenStore.load(args.token_cache, state["token_signature"])
        enc = state["encoder"]
        model = (model_factory() if model_factory else CrossEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
        model.load_state_dict(state["model"])
        rankings = rerank(model, tokens, qids, selected, args.candidate_k, args.batch_size,
                          args.device, args.precision, timed_progress("rerank_new_validation"))
        metrics = recall_at_k(gold, dict(zip(qids, rankings)), (10,))
        write_predictions(args.output_dir / "validation_candidates.csv", qids, rankings, catalog_ids, args.candidate_k)
        info.update(validation_complete=True, metrics=metrics, status="validated",
                    validation_sha256=sha256_file(args.output_dir / "validation_candidates.csv"))
        write_json(manifest_path, info)
        del model
    score = info["metrics"]["recall@10"]
    print(f"New retrieval + existing ranker validation Recall@10: {score:.6f}", flush=True)
    info["effective_validation_threshold"] = effective_threshold
    if score <= effective_threshold:
        info["status"] = "validation_not_improved"
        write_json(manifest_path, info)
        print(f"No gain over the strongest validation baseline ({effective_threshold:.6f}). No test reranking performed. Compare the new dense CSV with the previous submission.", flush=True)
        return info
    if not args.predict_test:
        print("Validation improved. To generate test predictions, rerun with --resume --predict-test.", flush=True)
        return info
    tokens = TokenStore.load(args.token_cache, state["token_signature"])
    enc = state["encoder"]
    model = (model_factory() if model_factory else CrossEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
    model.load_state_dict(state["model"])
    del state
    test_ids = [row["query_id"] for row in data.test]
    fused = weighted_candidates(read_sources("test", test_ids), weights, item_ids, args.candidate_k)
    parts = args.output_dir / "parts"
    parts.mkdir(exist_ok=True)
    predictions = []
    report = timed_progress("rerank_new_test")
    for start in range(0, len(test_ids), 128):
        identifiers = test_ids[start:start + 128]
        path = parts / f"{start:08d}.json"
        if path.exists():
            part = read_json(path)
            if part["signature"] != signature or part["query_ids"] != identifiers:
                raise ValueError("Prediction part settings/IDs differ")
            rankings = part["rankings"]
            check_rankings(identifiers, rankings, catalog_ids, args.candidate_k)
        else:
            rankings = rerank(model, tokens, identifiers, fused[start:start + 128], args.candidate_k,
                              args.batch_size, args.device, args.precision)
            write_json(path, {"signature": signature, "query_ids": identifiers, "rankings": rankings})
        predictions.extend(rankings)
        report(min(start + 128, len(test_ids)), len(test_ids))
    write_predictions(args.output_dir / "test_candidates.csv", test_ids, predictions, catalog_ids, args.candidate_k)
    filename = f"{args.student_id}_final.csv"
    write_predictions(args.output_dir / filename, test_ids, [row[:10] for row in predictions], catalog_ids, 10)
    info.update(status="completed", submission_file=filename,
                output_sha256={path.name: sha256_file(path) for path in sorted(args.output_dir.glob("*"))
                               if path.is_file() and path.name != "run.json"})
    write_json(manifest_path, info)
    print(f"Validated submission: {filename} (not uploaded to Kaggle); output={args.output_dir}", flush=True)
    return info


if __name__ == "__main__":
    run(parser().parse_args())
