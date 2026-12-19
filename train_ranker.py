"""Listwise learning-to-rank fine-tuning; full backbone receives gradients."""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.cross_encoder import CrossEncoder, mixed_precision, rerank
from src.data import load_project_data, read_json, select_queries, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import configure_local_hf, timed_progress, verified_split
from src.evaluation import recall_at_k, write_predictions
from src.ranking import (RANKING_VERSION, TokenStore, load_checkpoint, read_candidates,
                         sample_group, save_checkpoint)
from src.reproducibility import environment_info, seed_everything


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ranker_training"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/ranker_tokens"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4, help="Query groups per batch; each group contains five pairs by default")
    p.add_argument("--gradient-accumulation", type=int, default=4)
    p.add_argument("--inference-batch-size", type=int, default=32)
    p.add_argument("--hard-negatives", type=int, default=3)
    p.add_argument("--random-negatives", type=int, default=1)
    p.add_argument("--hard-pool", type=int, default=50)
    p.add_argument("--query-budget", type=int, default=192)
    p.add_argument("--product-budget", type=int, default=160)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--head-learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.1)
    p.add_argument("--save-every-steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--warmup-only", action="store_true")
    p.add_argument("--init-checkpoint", type=Path, help="Start a NEW training stage from a previous ranker; optimizer/scheduler reset")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def load_inputs(args, tokenizer_factory=None):
    data = load_project_data(args.data_dir, strict_counts=not args.allow_small_data)
    prepared = read_json(args.ranking_data / "manifest.json")
    if prepared["status"] != "completed" or prepared["signature"]["data_sha256"] != data.fingerprints:
        raise ValueError("Ranking data is incomplete or uses different source files")
    split = verified_split(data.train, data.fingerprints["train_gold.json"], args.ranking_data / "split.json", 42, .1)
    catalog_ids = {row["item_id"] for row in data.catalog}
    rows = {"train": select_queries(data.train, split["train_query_ids"]),
            "validation": select_queries(data.train, split["validation_query_ids"]), "test": data.test}
    candidates = {}
    for name in ("train", "validation", "test"):
        path = args.ranking_data / f"{name}_candidates.csv"
        if sha256_file(path) != prepared["output_sha256"][path.name]:
            raise ValueError("Prepared candidate checksum mismatch")
        candidates[name] = read_candidates(path, [row["query_id"] for row in rows[name]], catalog_ids)
    enc = prepared["signature"]["encoder"]
    token_signature = {"ranking_version": RANKING_VERSION, "data_sha256": data.fingerprints,
                       "model_name": enc["model_name"], "revision": enc["revision"],
                       "query_budget": args.query_budget, "product_budget": args.product_budget,
                       "review_allocation": "equal budgets across five reviews; four SEP delimiters"}
    if (args.token_cache / "tokens.json").exists():
        tokens = TokenStore.load(args.token_cache, token_signature)
    else:
        configure_local_hf(args.hf_cache)
        if tokenizer_factory is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
                                                       cache_dir=str(args.hf_cache.resolve() / "hub"), trust_remote_code=False)
        else:
            tokenizer = tokenizer_factory()
        tokens = TokenStore.build(data.catalog, data.train + data.test, tokenizer,
                                  args.query_budget, args.product_budget, timed_progress("tokenize_pairs"))
        tokens.save(args.token_cache, token_signature)
    return data, prepared, rows, candidates, tokens, token_signature


def make_training_batch(indices, epoch, rows, candidates, tokens, args):
    query_ids, items, targets = [], [], []
    for index in indices:
        row = rows[index]
        group, target = sample_group(row["item_id"], candidates[index][:args.hard_pool], tokens.item_ids,
                                    args.seed + epoch * 1000003 + index,
                                    args.hard_negatives, args.random_negatives)
        query_ids.extend([row["query_id"]] * len(group))
        items.extend(group)
        targets.append(target)
    return tokens.pairs(query_ids, items, args.device), torch.tensor(targets, device=args.device)


def train(args, model_factory=None, tokenizer_factory=None):
    if (min(args.epochs, args.batch_size, args.gradient_accumulation, args.inference_batch_size,
            args.save_every_steps, args.hard_negatives) < 1 or args.random_negatives < 0
            or args.hard_pool < args.hard_negatives or not 0 <= args.warmup_ratio < 1
            or args.learning_rate <= 0 or args.head_learning_rate <= 0 or args.weight_decay < 0):
        raise ValueError("Invalid training hyperparameters")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use the course GPU kernel")
    if args.precision == "fp16" and args.device != "cuda":
        raise ValueError("CPU tests require --precision fp32")
    if args.resume and args.warmup_only:
        raise ValueError("Warmup is disposable and cannot resume")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        raise ValueError("Output directory exists; use --resume for an interrupted run or choose a new name")
    seed_everything(args.seed)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, prepared, rows, candidates, tokens, token_signature = load_inputs(args, tokenizer_factory)
    if args.hard_pool > prepared["signature"]["candidate_k"]:
        raise ValueError("Hard-negative pool exceeds prepared candidate depth")
    enc = prepared["signature"]["encoder"]
    signature = {"ranking_version": RANKING_VERSION, "prepared_sha256": sha256_file(args.ranking_data / "manifest.json"),
                 "token_signature": token_signature,
                 "settings": {key: value for key, value in vars(args).items()
                              if key not in ("resume", "output_dir", "data_dir", "ranking_data", "token_cache", "hf_cache", "init_checkpoint")},
                 "objective": "listwise cross-entropy; shuffled positive plus hard/random negatives",
                 "backbone_trainable": True}
    if args.init_checkpoint is not None:
        signature["init_checkpoint_sha256"] = sha256_file(args.init_checkpoint)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    environment = environment_info()
    for package in ("torch", "transformers", "tokenizers", "huggingface-hub"):
        environment[package] = importlib.metadata.version(package)
    environment["source_sha256"].update({name: sha256_file(Path(__file__).resolve().parent / name)
                                       for name in ("train_ranker.py", "prepare_ranking.py")})
    run_info = {"status": "running", "method": "fine_tuning_with_learning_to_rank", "signature": signature,
                "config": config, "environment": environment, "history": [], "kaggle_recall_at_10": None}
    if args.resume:
        previous = read_json(args.output_dir / "run.json")
        if previous["status"] == "completed":
            raise ValueError("Training has already completed; run prediction with best.pt")
        if previous["signature"] != signature:
            raise ValueError("Resume settings/data differ from the saved run")
    write_json(args.output_dir / "run.json", run_info)
    model = (model_factory() if model_factory else CrossEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
    if args.init_checkpoint is not None:
        initial = load_checkpoint(args.init_checkpoint)
        if initial["token_signature"]["data_sha256"] != data.fingerprints:
            raise ValueError("Initial ranker was trained on different source data")
        expected_parent = prepared.get("parent_preparation_sha256", signature["prepared_sha256"])
        if initial["signature"]["prepared_sha256"] != expected_parent:
            raise ValueError("Initial ranker split/provenance differs from the declared parent preparation")
        if initial["token_signature"]["query_budget"] != args.query_budget or initial["token_signature"]["product_budget"] != args.product_budget:
            raise ValueError("This adaptation experiment keeps the original ranker token budgets; use matching settings")
        model.load_state_dict(initial["model"])
        print("Loaded previous ranker weights. Starting a NEW stage with a fresh optimizer/schedule.", flush=True)
        del initial
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.learning_rate},
        {"params": model.scorer.parameters(), "lr": args.head_learning_rate},
    ], weight_decay=args.weight_decay)
    batches = math.ceil(len(rows["train"]) / args.batch_size)
    total_steps = math.ceil(batches / args.gradient_accumulation) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_factor(step):
        if warmup_steps and step < warmup_steps:
            return max(step, 1) / warmup_steps
        return max(0., (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.cuda.amp.GradScaler(enabled=args.device == "cuda" and args.precision == "fp16")
    start_epoch, start_batch, global_step, best, history = 0, 0, 0, -1., []
    if args.resume:
        state = load_checkpoint(args.output_dir / "last.pt")
        if state["signature"] != signature:
            raise ValueError("Checkpoint signature differs from requested training")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, start_batch, global_step = state["epoch"], state["next_batch"], state["global_step"]
        best, history = state["best_recall_at_10"], state["history"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
        print(f"Resumed at epoch={start_epoch + 1}, batch={start_batch}, optimizer_step={global_step}", flush=True)

    def checkpoint(epoch, next_batch):
        save_checkpoint(args.output_dir / "last.pt", {
            "signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "next_batch": next_batch, "global_step": global_step, "best_recall_at_10": best,
            "history": history, "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda" else [],
        })

    if args.warmup_only:
        inputs, targets = make_training_batch(list(range(min(args.batch_size, len(rows["train"])))),
                                             0, rows["train"], candidates["train"], tokens, args)
        model.train()
        with mixed_precision(args.device, args.precision):
            scores = model(**inputs).reshape(len(targets), -1)
            loss = F.cross_entropy(scores.float(), targets)
        if not torch.isfinite(loss):
            raise ValueError("Warmup loss is non-finite")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        rerank(model, tokens, [row["query_id"] for row in rows["validation"][:2]],
               candidates["validation"][:2], 10, args.inference_batch_size, args.device, args.precision)
        run_info.update(status="completed", warmup_only=True, warmup_loss=float(loss.detach()))
        write_json(args.output_dir / "run.json", run_info)
        print("Ranking warmup passed: a real forward/backward/update and candidate reranking completed. Weights discarded.", flush=True)
        return run_info

    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        indices = list(range(len(rows["train"])))
        random.Random(args.seed + epoch).shuffle(indices)
        report = timed_progress(f"train_epoch_{epoch + 1}")
        model.train()
        batch_begin = start_batch if epoch == start_epoch else 0
        losses = []
        for batch in range(batch_begin, batches):
            chosen = indices[batch * args.batch_size:(batch + 1) * args.batch_size]
            inputs, targets = make_training_batch(chosen, epoch, rows["train"], candidates["train"], tokens, args)
            segment_begin = (batch // args.gradient_accumulation) * args.gradient_accumulation
            segment_size = min(args.gradient_accumulation, batches - segment_begin)
            with mixed_precision(args.device, args.precision):
                scores = model(**inputs).reshape(len(targets), -1)
                loss = F.cross_entropy(scores.float(), targets)
            if not torch.isfinite(loss):
                raise ValueError("Training loss is non-finite; resume the last valid checkpoint or try fp32 in a new run")
            scaler.scale(loss / segment_size).backward()
            losses.append(float(loss.detach()))
            if (batch + 1) % args.gradient_accumulation == 0 or batch + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.save_every_steps == 0:
                    checkpoint(epoch, batch + 1)
                    print(f"Checkpoint saved: optimizer_step={global_step}", flush=True)
            if (batch + 1) % 50 == 0 or batch + 1 == batches:
                report(batch + 1 - batch_begin, batches - batch_begin)
                print(f"mean_recent_loss={np.mean(losses[-50:]):.6f}", flush=True)
        # Store an epoch-end resume point before potentially lengthy validation.
        checkpoint(epoch, batches)
        valid_ids = [row["query_id"] for row in rows["validation"]]
        rankings = rerank(model, tokens, valid_ids, candidates["validation"], prepared["signature"]["rerank_k"],
                          args.inference_batch_size, args.device, args.precision,
                          timed_progress(f"validate_epoch_{epoch + 1}"))
        metrics = recall_at_k({row["query_id"]: row["item_id"] for row in rows["validation"]},
                              dict(zip(valid_ids, rankings)), (10,))
        history.append({"epoch": epoch + 1, "mean_loss_this_segment": float(np.mean(losses)) if losses else None, **metrics})
        print(f"Ranking validation epoch {epoch + 1}: recall@10={metrics['recall@10']:.6f}", flush=True)
        if metrics["recall@10"] > best:
            best = metrics["recall@10"]
            valid_path = args.output_dir / "best_validation_candidates.csv"
            write_predictions(valid_path, valid_ids, rankings, set(tokens.item_ids), prepared["signature"]["candidate_k"])
            save_checkpoint(args.output_dir / "best.pt", {
                "signature": signature, "model": model.state_dict(), "encoder": enc,
                "token_signature": token_signature, "epoch": epoch + 1, "validation_metrics": metrics,
                "validation_candidates_sha256": sha256_file(valid_path),
            })
            print(f"Best model saved: epoch={epoch + 1}, recall@10={best:.6f}", flush=True)
        checkpoint(epoch + 1, 0)
        run_info.update(history=history, best_recall_at_10=best, optimizer_steps=global_step,
                        seconds=time.perf_counter() - started)
        write_json(args.output_dir / "run.json", run_info)
    run_info.update(status="completed", best_checkpoint="best.pt", history=history,
                    best_recall_at_10=best, optimizer_steps=global_step, seconds=time.perf_counter() - started)
    write_json(args.output_dir / "run.json", run_info)
    print(f"Training completed. Best validation recall@10={best:.6f}; next run predict_ranker.py", flush=True)
    return run_info


if __name__ == "__main__":
    train(parser().parse_args())
