"""One-epoch warm-start adaptation with original text budgets and safe prediction gate."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data import read_json, sha256_file
from src.dense import default_hf_cache
from train_ranker import parser as training_parser, train
from predict_ranker import parser as prediction_parser, predict


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("warmup", "train", "predict"), default="train")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_adapted_data"))
    p.add_argument("--parent-checkpoint", type=Path, default=Path("artifacts/ranker_training/best.pt"))
    p.add_argument("--training-dir", type=Path, default=Path("artifacts/ranker_adapted_training"))
    p.add_argument("--warmup-dir", type=Path, default=Path("artifacts/ranker_adapted_warmup"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ranker_adapted"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/ranker_tokens"))
    p.add_argument("--new-dense-run", type=Path, default=Path("artifacts/dense_supervised"))
    p.add_argument("--fusion-run", type=Path, default=Path("artifacts/fusion_tuned"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--inference-batch-size", type=int, default=32)
    p.add_argument("--gradient-accumulation", type=int, default=4)
    p.add_argument("--query-budget", type=int, default=192)
    p.add_argument("--product-budget", type=int, default=160)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def run(args, train_function=train, predict_function=predict):
    common = ["--data-dir", str(args.data_dir), "--ranking-data", str(args.ranking_data),
              "--token-cache", str(args.token_cache), "--hf-cache", str(args.hf_cache),
              "--device", args.device, "--precision", args.precision]
    if args.allow_small_data:
        common.append("--allow-small-data")
    prepared = read_json(args.ranking_data / "manifest.json")
    if prepared["status"] != "completed":
        raise ValueError("Complete adaptation candidate preparation first")
    if args.mode in ("train", "warmup"):
        command = common + ["--init-checkpoint", str(args.parent_checkpoint),
            "--output-dir", str(args.warmup_dir if args.mode == "warmup" else args.training_dir),
            "--epochs", "1", "--learning-rate", "1e-5", "--head-learning-rate", "5e-5", "--seed", "43",
            "--batch-size", str(args.batch_size), "--gradient-accumulation", str(args.gradient_accumulation),
            "--inference-batch-size", str(args.inference_batch_size),
            "--query-budget", str(args.query_budget), "--product-budget", str(args.product_budget),
            "--hard-pool", str(prepared["signature"]["candidate_k"])]
        if args.mode == "warmup":
            command.append("--warmup-only")
        elif args.resume:
            command.append("--resume")
        return train_function(training_parser().parse_args(command))

    training = read_json(args.training_dir / "run.json")
    dense = read_json(args.new_dense_run / "run.json")
    if training["status"] != "completed" or training.get("warmup_only") or dense["status"] != "completed":
        raise ValueError("Adaptation training and supervised dense prediction must be complete")
    data_hashes = prepared["signature"]["data_sha256"]
    if dense["data_sha256"] != data_hashes or training["signature"]["prepared_sha256"] != sha256_file(args.ranking_data / "manifest.json"):
        raise ValueError("Prediction gate source data/preparation mismatch")
    threshold = dense["metrics"]["recall@10"]
    if (args.fusion_run / "run.json").exists():
        fusion = read_json(args.fusion_run / "run.json")
        if fusion.get("data_sha256") == data_hashes and fusion.get("submission_created"):
            threshold = max(threshold, fusion["best_validation_recall_at_10"])
    score = training["best_recall_at_10"]
    print(f"Adapted ranker validation Recall@10: {score:.6f}; strongest saved baseline: {threshold:.6f}", flush=True)
    if score <= threshold:
        print("No validation improvement. Test prediction skipped; retain the existing dense/fusion submission.", flush=True)
        return {"status": "skipped", "validation_recall_at_10": score, "threshold": threshold}
    command = common + ["--checkpoint", str(args.training_dir / "best.pt"), "--output-dir", str(args.output_dir),
                         "--student-id", args.student_id, "--batch-size", str(args.inference_batch_size)]
    if args.resume:
        command.append("--resume")
    return predict_function(prediction_parser().parse_args(command))


if __name__ == "__main__":
    run(parser().parse_args())
