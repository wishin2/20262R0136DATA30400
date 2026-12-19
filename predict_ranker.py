"""Resumable test reranking using the best validation-selected checkpoint."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from src.cross_encoder import CrossEncoder, rerank
from src.data import load_project_data, read_json, select_queries, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import timed_progress
from src.evaluation import check_rankings, recall_at_k, write_predictions
from src.ranking import TokenStore, load_checkpoint, read_candidates
from src.reproducibility import seed_everything


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/ranker_training/best.pt"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/ranker_tokens"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ranker_baseline"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def predict(args, model_factory=None):
    seed_everything(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if args.device != "cuda" and args.precision == "fp16" or args.batch_size < 1:
        raise ValueError("Invalid inference precision/batch size")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    prepared = read_json(args.ranking_data / "manifest.json")
    if prepared["status"] != "completed" or prepared["signature"]["data_sha256"] != data.fingerprints:
        raise ValueError("Ranking preparation is incomplete or source data changed")
    state = load_checkpoint(args.checkpoint)
    if state["signature"]["prepared_sha256"] != sha256_file(args.ranking_data / "manifest.json"):
        raise ValueError("Checkpoint was trained with different candidates/data")
    signature = {"checkpoint_sha256": sha256_file(args.checkpoint),
                 "prepared_sha256": sha256_file(args.ranking_data / "manifest.json"),
                 "student_id": args.student_id, "precision": args.precision,
                 "device": args.device, "batch_size": args.batch_size}
    manifest_path = args.output_dir / "run.json"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume:
            raise ValueError("Output exists; use --resume for interrupted prediction or a new output directory")
        old = read_json(manifest_path)
        if old["status"] == "completed":
            raise ValueError("Prediction is already completed")
        if old["signature"] != signature:
            raise ValueError("Resume settings/checkpoint differ; use a new output directory")
    elif args.resume:
        raise ValueError("No interrupted prediction exists at output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "method": "hybrid_candidates_finetuned_cross_encoder", "signature": signature,
                "selected_epoch": state["epoch"], "validation_metrics": state["validation_metrics"],
                "training_signature": state["signature"], "kaggle_recall_at_10": None}
    write_json(manifest_path, manifest)
    tokens = TokenStore.load(args.token_cache, state["token_signature"])
    enc = state["encoder"]
    model = (model_factory() if model_factory else CrossEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
    model.load_state_dict(state["model"])
    del state["model"]
    catalog_ids = {row["item_id"] for row in data.catalog}
    split = read_json(args.ranking_data / "split.json")
    valid = select_queries(data.train, split["validation_query_ids"])
    valid_ids = [row["query_id"] for row in valid]
    rerank_k = prepared["signature"]["rerank_k"]
    depth = prepared["signature"]["candidate_k"]
    valid_source = args.ranking_data / "validation_candidates.csv"
    test_source = args.ranking_data / "test_candidates.csv"
    for path in (valid_source, test_source):
        if sha256_file(path) != prepared["output_sha256"][path.name]:
            raise ValueError("Prepared candidates changed after training")
    best_valid = args.checkpoint.parent / "best_validation_candidates.csv"
    if best_valid.exists() and sha256_file(best_valid) == state["validation_candidates_sha256"]:
        valid_rankings = read_candidates(best_valid, valid_ids, catalog_ids)
    else:
        original = read_candidates(valid_source, valid_ids, catalog_ids)
        valid_rankings = rerank(model, tokens, valid_ids, original, rerank_k, args.batch_size,
                                args.device, args.precision, timed_progress("rerank_validation"))
    metrics = recall_at_k({row["query_id"]: row["item_id"] for row in valid}, dict(zip(valid_ids, valid_rankings)), (10,))
    write_predictions(args.output_dir / "validation_candidates.csv", valid_ids, valid_rankings, catalog_ids, depth)
    write_json(args.output_dir / "metrics.json", {"split": "validation", "queries": len(valid), **metrics})
    print("Best ranking local validation: " + ", ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)
    test_ids = [row["query_id"] for row in data.test]
    candidates = read_candidates(test_source, test_ids, catalog_ids)
    parts_dir = args.output_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    rankings = []
    started = time.perf_counter()
    report = timed_progress("rerank_test")
    for start in range(0, len(test_ids), 128):
        qids = test_ids[start:start + 128]
        path = parts_dir / f"{start:08d}.json"
        if path.exists():
            part = read_json(path)
            if part["query_ids"] != qids or part["signature"] != signature:
                raise ValueError("Prediction part IDs/checkpoint differ")
            local = part["rankings"]
            check_rankings(qids, local, catalog_ids, depth)
        else:
            local = rerank(model, tokens, qids, candidates[start:start + 128], rerank_k,
                           args.batch_size, args.device, args.precision)
            write_json(path, {"signature": signature, "query_ids": qids, "rankings": local})
        rankings.extend(local)
        report(min(start + 128, len(test_ids)), len(test_ids))
    write_predictions(args.output_dir / "test_candidates.csv", test_ids, rankings, catalog_ids, depth)
    filename = f"{args.student_id}_final.csv"
    write_predictions(args.output_dir / filename, test_ids, [ranking[:10] for ranking in rankings], catalog_ids, 10)
    manifest.update(status="completed", metrics=metrics, seconds=time.perf_counter() - started,
                    submission_file=filename,
                    output_sha256={path.name: sha256_file(path) for path in sorted(args.output_dir.glob("*"))
                                   if path.is_file() and path.name != "run.json"})
    write_json(manifest_path, manifest)
    print(f"Validated submission: {filename} (not uploaded to Kaggle); outputs={args.output_dir}", flush=True)
    return manifest


if __name__ == "__main__":
    predict(parser().parse_args())
