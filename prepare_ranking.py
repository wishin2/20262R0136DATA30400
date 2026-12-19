"""Reuse baseline artifacts, fuse candidates, and mine training-only negatives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.bm25 import BM25Index
from src.data import load_project_data, read_json, select_queries, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import TextEncoder, cached_embeddings, search_dense, timed_progress, verified_split
from src.evaluation import recall_at_k, write_predictions
from src.ranking import RANKING_VERSION, fuse_candidates, read_candidates
from src.reproducibility import seed_everything


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--bm25-run", type=Path, default=Path("artifacts/bm25_baseline"))
    p.add_argument("--dense-run", type=Path, default=Path("artifacts/dense_baseline"))
    p.add_argument("--bm25-index", type=Path, default=Path("artifacts/bm25_index"))
    p.add_argument("--dense-cache", type=Path, default=Path("artifacts/dense_cache"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--candidate-k", type=int, default=100)
    p.add_argument("--rerank-k", type=int, default=50)
    p.add_argument("--rrf-constant", type=float, default=60.)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def prepare(args, encoder_factory=TextEncoder):
    seed_everything(42)
    if not 10 <= args.rerank_k <= args.candidate_k or args.batch_size < 1:
        raise ValueError("Require 10 <= rerank-k <= candidate-k and positive batch size")
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    source = {"bm25": read_json(args.bm25_run / "run.json"), "dense": read_json(args.dense_run / "run.json")}
    for name, run in source.items():
        if run.get("status") != "completed" or run.get("partial_validation") or run.get("warmup_only", False):
            raise ValueError(f"{name} run must have completed full validation and test prediction")
        if run["data_sha256"] != data.fingerprints or not run.get("submission_file"):
            raise ValueError(f"{name} artifacts use different data or have no completed test prediction")
    split = verified_split(data.train, data.fingerprints["train_gold.json"], args.bm25_run / "split.json", 42, .1)
    dense_split = verified_split(data.train, data.fingerprints["train_gold.json"], args.dense_run / "split.json", 42, .1)
    if split != dense_split:
        raise ValueError("BM25 and dense splits differ")
    if args.output_dir.exists() and (args.output_dir / "manifest.json").exists():
        old = read_json(args.output_dir / "manifest.json")
        if old.get("status") == "completed":
            raise ValueError("Ranking data already exists. Reuse it in training or choose a new output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = select_queries(data.train, split["train_query_ids"])
    valid = select_queries(data.train, split["validation_query_ids"])
    item_ids = [row["item_id"] for row in data.catalog]
    catalog_ids = set(item_ids)
    enc = source["dense"]["encoder"]
    if args.candidate_k > min(source["bm25"]["config"]["top_k"], source["dense"]["config"]["top_k"]):
        raise ValueError("candidate-k exceeds stored baseline candidate depth")
    source_hashes = {"bm25_run": sha256_file(args.bm25_run / "run.json"),
                     "dense_run": sha256_file(args.dense_run / "run.json")}
    signature = {"ranking_version": RANKING_VERSION, "data_sha256": data.fingerprints,
                 "sources": source_hashes, "encoder": enc, "candidate_k": args.candidate_k,
                 "rerank_k": args.rerank_k, "rrf_constant": args.rrf_constant, "seed": 42}
    if (args.output_dir / "manifest.json").exists():
        if read_json(args.output_dir / "manifest.json")["signature"] != signature:
            raise ValueError("Incomplete preparation uses different settings; use a new output directory")
    manifest = {"status": "running", "signature": signature, "split": split,
                "training_queries": len(train), "validation_queries": len(valid), "test_queries": len(data.test),
                "note": "Validation/test gold is never injected; positive injection is training-only."}
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "split.json", split)

    metrics = {}
    for name, rows in (("validation", valid), ("test", data.test)):
        qids = [row["query_id"] for row in rows]
        lists = {}
        for method, folder in (("bm25", args.bm25_run), ("dense", args.dense_run)):
            filename = f"{name}_candidates.csv"
            path = folder / filename
            if sha256_file(path) != source[method]["output_sha256"].get(filename):
                raise ValueError("Baseline candidate file checksum differs from its recorded run")
            lists[method] = read_candidates(path, qids, catalog_ids)
        fused = fuse_candidates(lists["bm25"], lists["dense"], item_ids, args.candidate_k, args.rrf_constant)
        write_predictions(args.output_dir / f"{name}_candidates.csv", qids, fused, catalog_ids, args.candidate_k)
        if name == "validation":
            metrics = recall_at_k({row["query_id"]: row["item_id"] for row in rows}, dict(zip(qids, fused)),
                                  sorted({10, args.rerank_k, args.candidate_k}))
            print("Hybrid local validation: " + ", ".join(f"{k}={v:.6f}" for k, v in metrics.items()), flush=True)
        else:
            hybrid_dir = args.output_dir / "hybrid"
            write_predictions(hybrid_dir / f"{args.student_id}_final.csv", qids,
                              [ranking[:10] for ranking in fused], catalog_ids, 10)
    write_json(args.output_dir / "hybrid_metrics.json", metrics)
    print("Reusing catalog embeddings from the completed dense baseline...", flush=True)
    expected = {**enc, "kind": "catalog", "source_sha256": data.fingerprints["catalog.json"]}
    cache_header = read_json(args.dense_cache / "catalog" / "cache.json")

    def missing_catalog(_):
        raise ValueError("Dense catalog cache is incomplete; finish the dense baseline first")

    products, _ = cached_embeddings(data.catalog, "item_id", args.dense_cache / "catalog", expected,
                                     missing_catalog, cache_header["shard_size"], timed_progress("load_catalog_cache"))
    train_ids_hash = hashlib.sha256(json.dumps(split["train_query_ids"]).encode()).hexdigest()
    train_signature = {**enc, "kind": "ranking_train", "source_sha256": data.fingerprints["train_gold.json"],
                       "training_ids_sha256": train_ids_hash}
    encoder = [None]

    def encode(rows):
        if encoder[0] is None:
            encoder[0] = encoder_factory(enc["model_name"], enc["revision"], args.device, enc["precision"],
                                         args.hf_cache, args.batch_size)
        return encoder[0].encode_queries(rows, enc["review_max_length"])

    train_vectors, _ = cached_embeddings(train, "query_id", args.dense_cache / "ranking_train", train_signature,
                                         encode, 256, timed_progress("encode_training_reviews"))
    dense_candidates = search_dense(train_vectors, products, item_ids, args.candidate_k, 128, args.device,
                                    timed_progress("mine_dense_training"))
    cfg = source["bm25"]["config"]
    bm25_signature = BM25Index.signature_for(data.fingerprints["catalog.json"], cfg["k1"], cfg["b"], cfg["title_repeat"])
    index = BM25Index.load(args.bm25_index, bm25_signature)
    if index.item_ids != item_ids:
        raise ValueError("BM25 catalog order differs")
    lexical, _ = index.search(train, args.candidate_k, 32, cfg["query_term_frequency"], timed_progress("mine_bm25_training"))
    fused_train = fuse_candidates(lexical, dense_candidates, item_ids, args.candidate_k, args.rrf_constant)
    write_predictions(args.output_dir / "train_candidates.csv", split["train_query_ids"], fused_train, catalog_ids, args.candidate_k)
    # Only aggregate coverage; training labels are kept out of validation/test candidates.
    manifest.update(status="completed", hybrid_validation_metrics=metrics,
                    train_retrieved_gold_fraction=float(np.mean([row["item_id"] in ranking for row, ranking in zip(train, fused_train)])),
                    output_sha256={path.name: sha256_file(path) for path in sorted(args.output_dir.glob("*"))
                                   if path.is_file() and path.name != "manifest.json"})
    write_json(args.output_dir / "manifest.json", manifest)
    print(f"Ranking preparation completed: {args.output_dir}; training={len(train)}, validation={len(valid)}", flush=True)
    return manifest


if __name__ == "__main__":
    prepare(parser().parse_args())
