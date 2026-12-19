"""Unsupervised dense retrieval with local Contriever inference (no external LLM calls)."""
from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data import load_project_data, select_queries, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import (DEFAULT_MODEL, DEFAULT_REVISION, DENSE_VERSION, MODEL_SOURCE,
                       TextEncoder, cached_embeddings, search_dense, timed_progress, verified_split)
from src.evaluation import recall_at_k, write_predictions
from src.reproducibility import environment_info, seed_everything


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--split-file", type=Path, help="Use artifacts/bm25_baseline/split.json for an identical comparison")
    result.add_argument("--cache-dir", type=Path, default=Path("artifacts/dense_cache"))
    result.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    result.add_argument("--student-id")
    result.add_argument("--model-name", default=DEFAULT_MODEL)
    result.add_argument("--revision", default=DEFAULT_REVISION)
    result.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    result.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--search-batch-size", type=int, default=128)
    result.add_argument("--product-max-length", type=int, default=256)
    result.add_argument("--review-max-length", type=int, default=256)
    result.add_argument("--shard-size", type=int, default=256)
    result.add_argument("--top-k", type=int, default=100)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--validation-fraction", type=float, default=0.1)
    result.add_argument("--validation-limit", type=int)
    result.add_argument("--skip-test", action="store_true")
    result.add_argument("--warmup-only", action="store_true", help="Encode <=16 products and <=2 queries; no recall scores/submission")
    result.add_argument("--allow-small-data", action="store_true", help="Synthetic tests only")
    return result


def run(args, encoder_factory=TextEncoder):
    if not args.warmup_only and not args.skip_test and (
            not args.student_id or not re.fullmatch(r"[A-Za-z0-9_-]+", args.student_id)):
        raise ValueError("Use --student-id, --skip-test or --warmup-only")
    if (min(args.batch_size, args.search_batch_size, args.shard_size) < 1 or args.top_k < 10
            or not 2 <= args.product_max_length <= 512 or not 2 <= args.review_max_length <= 512
            or args.validation_limit is not None and args.validation_limit < 1):
        raise ValueError("Invalid batch size, top-k, max length or validation limit")
    if args.model_name != DEFAULT_MODEL and args.revision == DEFAULT_REVISION:
        raise ValueError("A different model requires its own explicit --revision and training-data verification")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("output-dir must be new/empty. Use a new name; completed embedding shards will be reused.")
    seed_everything(args.seed)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; check the selected PyTorch kernel")
    if args.precision == "fp16" and args.device != "cuda":
        raise ValueError("Use --precision fp32 for CPU execution")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    print("Loading dataset (review contents are not logged)...", flush=True)
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    if args.top_k > len(data.catalog):
        raise ValueError("top-k exceeds catalog size")
    split = verified_split(data.train, data.fingerprints["train_gold.json"], args.split_file,
                           args.seed, args.validation_fraction)
    validation_ids = split["validation_query_ids"]
    if args.validation_limit:
        validation_ids = validation_ids[:args.validation_limit]
    validation = select_queries(data.train, validation_ids)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "split.json", split)
    encoder_signature = {
        "dense_version": DENSE_VERSION, "model_name": args.model_name, "revision": args.revision,
        "precision": args.precision, "product_max_length": args.product_max_length,
        "review_max_length": args.review_max_length,
        "pooling": "attention-mask mean, float32 accumulation, including special tokens",
        "normalization": "per-text L2; average nonempty review vectors; final L2",
        "query_aggregation": "five reviews encoded separately; empty text excluded",
        "product_fields": ["title", "store", "features", "description"],
        "text_preprocessing": "shared normalize_text v1: HTML cleanup, NFKC, casefold",
    }
    versions = environment_info()
    for package in ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    source_root = Path(__file__).resolve().parent
    versions["source_sha256"].update({name: sha256_file(source_root / name)
                                    for name in ("run_dense.py", "requirements-dense.txt", "run_dense.sh")})
    manifest = {
        "status": "running", "method": "dense_retrieval", "trained_on_project_labels": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "encoder": encoder_signature, "environment": versions, "data_sha256": data.fingerprints,
        "validation_queries": len(validation), "validation_total_queries": len(split["validation_query_ids"]),
        "partial_validation": len(validation) != len(split["validation_query_ids"]),
        "warmup_only": args.warmup_only, "official_data_counts_required": not args.allow_small_data,
        "kaggle_recall_at_10": None, "model_provenance_url": MODEL_SOURCE,
    }
    write_json(output / "run.json", manifest)
    encoder = [None]

    def get_encoder():
        if encoder[0] is None:
            print("Loading pretrained encoder locally (first use downloads model files only)...", flush=True)
            encoder[0] = encoder_factory(args.model_name, args.revision, args.device, args.precision,
                                         args.hf_cache, args.batch_size)
        return encoder[0]

    if args.warmup_only:
        products, _ = get_encoder().encode_products(data.catalog[:16], args.product_max_length)
        queries, _ = get_encoder().encode_queries(validation[:2], args.review_max_length)
        search_dense(queries, products, [row["item_id"] for row in data.catalog[:16]],
                     min(10, len(products)), device=args.device)
        manifest.update(status="completed", seconds={"total": time.perf_counter() - started},
                        warmup_shapes={"products": list(products.shape), "queries": list(queries.shape)})
        write_json(output / "run.json", manifest)
        print("Warmup passed: model, pooling, five-review aggregation and search work. No performance score or submission produced.", flush=True)
        return manifest

    timings, diagnostics = {}, {}

    def encode_cached(rows, kind, source_hash):
        phase = time.perf_counter()
        is_catalog = kind == "catalog"
        encode = (lambda block: get_encoder().encode_products(block, args.product_max_length)) if is_catalog else (
            lambda block: get_encoder().encode_queries(block, args.review_max_length))
        vectors, info = cached_embeddings(
            rows, "item_id" if is_catalog else "query_id", args.cache_dir / kind,
            {**encoder_signature, "kind": kind, "source_sha256": source_hash}, encode,
            args.shard_size, timed_progress(f"encode_{kind}"),
        )
        timings[f"encode_{kind}"] = time.perf_counter() - phase
        diagnostics[kind] = info
        return vectors

    products = encode_cached(data.catalog, "catalog", data.fingerprints["catalog.json"])
    valid_vectors = encode_cached(validation, "validation", data.fingerprints["train_gold.json"])
    item_ids = [row["item_id"] for row in data.catalog]
    catalog_ids = set(item_ids)
    phase = time.perf_counter()
    valid_rankings = search_dense(valid_vectors, products, item_ids, args.top_k, args.search_batch_size,
                                  args.device, timed_progress("search_validation"))
    timings["search_validation"] = time.perf_counter() - phase
    metrics = recall_at_k({row["query_id"]: row["item_id"] for row in validation},
                          dict(zip(validation_ids, valid_rankings)),
                          sorted({10, args.top_k} | {k for k in (50, 100) if k <= args.top_k}))
    write_predictions(output / "validation_candidates.csv", validation_ids, valid_rankings, catalog_ids, args.top_k)
    write_json(output / "metrics.json", {"split": "validation", "queries": len(validation), **metrics})
    print("Local validation: " + ", ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)
    submission_name = None
    if not args.skip_test:
        test_vectors = encode_cached(data.test, "test", data.fingerprints["test_queries.json"])
        phase = time.perf_counter()
        rankings = search_dense(test_vectors, products, item_ids, args.top_k, args.search_batch_size,
                                args.device, timed_progress("search_test"))
        timings["search_test"] = time.perf_counter() - phase
        test_ids = [row["query_id"] for row in data.test]
        write_predictions(output / "test_candidates.csv", test_ids, rankings, catalog_ids, args.top_k)
        submission_name = f"{args.student_id}_final.csv"
        write_predictions(output / submission_name, test_ids, [row[:10] for row in rankings], catalog_ids, 10)
    timings["total"] = time.perf_counter() - started
    manifest.update(status="completed", metrics=metrics, seconds=timings, diagnostics=diagnostics,
                    submission_file=submission_name,
                    output_sha256={path.name: sha256_file(path) for path in sorted(output.glob("*"))
                                   if path.is_file() and path.name != "run.json"})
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
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        print("GPU out of memory. Restart the kernel, use --batch-size 16 (or 8), and choose a new output directory. Keep the same cache to resume completed shards.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
