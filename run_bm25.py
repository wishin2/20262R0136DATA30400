"""Run BM25 validation and official test prediction without logging review text."""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.bm25 import BM25Index
from src.data import dataset_summary, load_project_data, make_split, select_queries, sha256_file, write_json
from src.evaluation import recall_at_k, write_predictions
from src.reproducibility import environment_info, seed_everything


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True, help="New run directory; do not reuse a finished run")
    result.add_argument("--student-id", help="Used for <studentID>_final.csv; required unless --skip-test")
    result.add_argument("--index-dir", type=Path, help="Reusable catalog-only index; default: <output-dir>/index")
    result.add_argument("--rebuild-index", action="store_true")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--validation-fraction", type=float, default=0.1)
    result.add_argument("--validation-limit", type=int, help="Smoke check only: evaluate a prefix of the fixed validation IDs")
    result.add_argument("--skip-test", action="store_true", help="Validate only; do not create an official submission")
    result.add_argument("--top-k", type=int, default=100, help="Save candidates for later ranking; submission always uses 10")
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--k1", type=float, default=1.2)
    result.add_argument("--b", type=float, default=0.75)
    result.add_argument("--title-repeat", type=int, default=1)
    result.add_argument("--query-term-frequency", choices=("binary", "count"), default="binary")
    result.add_argument("--allow-small-data", action="store_true", help="Synthetic tests only: disable official dataset counts")
    return result


def progress_logger(stage: str):
    last = [-1]

    def report(done: int, total: int):
        bucket = int(10 * done / max(total, 1))
        if bucket != last[0] or done == total:
            print(f"{stage}: {done}/{total}", flush=True)
            last[0] = bucket
    return report


def run(args) -> dict:
    if not args.skip_test and (not args.student_id or not re.fullmatch(r"[A-Za-z0-9_-]+", args.student_id)):
        raise ValueError("Set --student-id to create <studentID>_final.csv, or use --skip-test")
    if args.validation_limit is not None and args.validation_limit < 1:
        raise ValueError("validation-limit must be positive")
    if args.top_k < 10 or args.batch_size < 1:
        raise ValueError("top-k must be at least 10 and batch-size must be positive")
    signature = BM25Index.signature_for("pending", args.k1, args.b, args.title_repeat)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("output-dir must be empty or new; choose a new run name")
    index_dir = (args.index_dir or output / "index").resolve()
    seed_everything(args.seed)
    started = time.perf_counter()
    print("Loading dataset (review contents are not logged)...", flush=True)
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    if args.top_k > len(data.catalog):
        raise ValueError("top-k exceeds the catalog size")
    signature["catalog_sha256"] = data.fingerprints["catalog.json"]
    output.mkdir(parents=True, exist_ok=True)
    split = make_split(data.train, args.validation_fraction, args.seed)
    write_json(output / "split.json", {**split, "train_gold_sha256": data.fingerprints["train_gold.json"]})
    write_json(output / "data_summary.json", dataset_summary(data))
    validation_ids = split["validation_query_ids"]
    if args.validation_limit is not None:
        validation_ids = validation_ids[:args.validation_limit]
    validation = select_queries(data.train, validation_ids)
    manifest = {
        "status": "running", "method": "bm25",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "environment": environment_info(), "data_sha256": data.fingerprints,
        "validation_queries": len(validation), "validation_total_queries": len(split["validation_query_ids"]),
        "partial_validation": len(validation) != len(split["validation_query_ids"]),
        "official_data_counts_required": not args.allow_small_data,
        "kaggle_recall_at_10": None,
        "note": "Local scores are not Kaggle scores. Record leaderboard results separately.",
        "split_file": "split.json", "index_directory": str(index_dir),
    }
    write_json(output / "run.json", manifest)
    index_started = time.perf_counter()
    if (index_dir / "index.json").exists() and not args.rebuild_index:
        print("Loading matching cached BM25 index...", flush=True)
        index = BM25Index.load(index_dir, signature)
    else:
        print("Building BM25 index over the full catalog...", flush=True)
        index = BM25Index.build(data.catalog, signature, progress_logger("index"))
        index.save(index_dir)
    if index.item_ids != [row["item_id"] for row in data.catalog]:
        raise ValueError("Cached index catalog order does not match dataset")
    index_seconds = time.perf_counter() - index_started
    catalog_ids = set(index.item_ids)
    validation_started = time.perf_counter()
    validation_rankings, validation_diagnostics = index.search(
        validation, args.top_k, args.batch_size, args.query_term_frequency, progress_logger("validation"),
    )
    validation_seconds = time.perf_counter() - validation_started
    cutoffs = sorted({10, args.top_k} | {k for k in (50, 100) if k <= args.top_k})
    metrics = recall_at_k(
        {row["query_id"]: row["item_id"] for row in validation},
        dict(zip(validation_ids, validation_rankings)), cutoffs,
    )
    write_predictions(output / "validation_candidates.csv", validation_ids, validation_rankings, catalog_ids, args.top_k)
    write_json(output / "metrics.json", {"split": "validation", "queries": len(validation), **metrics})
    print("Local validation: " + ", ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)
    test_seconds, submission_name = 0.0, None
    test_diagnostics = None
    if not args.skip_test:
        test_started = time.perf_counter()
        test_ids = [row["query_id"] for row in data.test]
        rankings, test_diagnostics = index.search(
            data.test, args.top_k, args.batch_size, args.query_term_frequency, progress_logger("test"),
        )
        write_predictions(output / "test_candidates.csv", test_ids, rankings, catalog_ids, args.top_k)
        submission_name = f"{args.student_id}_final.csv"
        write_predictions(output / submission_name, test_ids, [row[:10] for row in rankings], catalog_ids, 10)
        test_seconds = time.perf_counter() - test_started
    manifest.update({
        "status": "completed", "metrics": metrics, "index_statistics": index.statistics,
        "diagnostics": {"validation": validation_diagnostics, "test": test_diagnostics},
        "seconds": {"index": index_seconds, "validation_search": validation_seconds,
                    "test_search_and_write": test_seconds, "total": time.perf_counter() - started},
        "submission_file": submission_name,
        "output_sha256": {path.name: sha256_file(path) for path in sorted(output.glob("*"))
                          if path.is_file() and path.name != "run.json"},
    })
    write_json(output / "run.json", manifest)
    print(f"Completed. Outputs: {output}", flush=True)
    if submission_name:
        print(f"Validated submission: {submission_name} (not uploaded to Kaggle)", flush=True)
    return manifest


def main():
    try:
        run(parser().parse_args())
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
