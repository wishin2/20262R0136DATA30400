"""Train a dual encoder on project pairs, then generate improved dense candidates."""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.cross_encoder import mixed_precision
from src.data import read_json, sha256_file, write_json
from src.dense import default_hf_cache
from src.dense import cached_embeddings, search_dense, timed_progress
from src.dual_encoder import DualEncoder, contrastive_loss, encode_records, single_inputs
from src.evaluation import recall_at_k, write_predictions
from src.ranking import load_checkpoint, save_checkpoint
from src.reproducibility import environment_info, seed_everything
from train_ranker import load_inputs


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("train", "predict"), default="train")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/retriever_training"))
    p.add_argument("--checkpoint", type=Path, default=Path("artifacts/retriever_training/best.pt"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/retriever_tokens"))
    p.add_argument("--embedding-cache", type=Path, default=Path("artifacts/supervised_dense_cache"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32, help="Queries per training batch")
    p.add_argument("--encoder-chunk", type=int, default=16)
    p.add_argument("--inference-batch-size", type=int, default=64)
    p.add_argument("--gradient-accumulation", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=.05)
    p.add_argument("--query-budget", type=int, default=256)
    p.add_argument("--product-budget", type=int, default=253)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--save-every-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--student-id", default="2022190302")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--warmup-only", action="store_true")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def run(args, model_factory=None, tokenizer_factory=None):
    seed_everything(args.seed)
    if min(args.epochs, args.batch_size, args.encoder_chunk, args.inference_batch_size,
           args.gradient_accumulation, args.save_every_steps) < 1 or args.temperature <= 0 or args.learning_rate <= 0:
        raise ValueError("Invalid training parameters")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if args.device != "cuda" and args.precision == "fp16":
        raise ValueError("CPU tests require fp32")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data, prepared, rows, candidates, tokens, token_signature = load_inputs(args, tokenizer_factory)
    if not 10 <= args.top_k <= len(tokens.item_ids):
        raise ValueError("top-k must fit the catalog")
    enc = prepared["signature"]["encoder"]
    model = (model_factory() if model_factory else DualEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info_path = args.output_dir / "run.json"
    item_ids = tokens.item_ids

    def embeddings(kind, records, field, name):
        return encode_records(model, tokens, kind, records, field, args.device, args.precision,
                              args.inference_batch_size, timed_progress(name))

    if args.mode == "predict":
        if args.warmup_only:
            raise ValueError("warmup-only is a training check")
        checkpoint = load_checkpoint(args.checkpoint)
        if (checkpoint["signature"]["token_signature"] != token_signature
                or checkpoint["signature"]["prepared_sha256"] != sha256_file(args.ranking_data / "manifest.json")):
            raise ValueError("Checkpoint data/token settings differ")
        model.load_state_dict(checkpoint["model"])
        del checkpoint["model"]
        signature = {"checkpoint_sha256": sha256_file(args.checkpoint), "token_signature": token_signature,
                     "precision": args.precision, "top_k": args.top_k}
        if info_path.exists():
            old = read_json(info_path)
            if not args.resume or old["status"] == "completed" or old["signature"] != signature:
                raise ValueError("Prediction output exists; --resume requires matching incomplete prediction")
        elif any(args.output_dir.iterdir()):
            raise ValueError("Prediction output directory must be new")
        info = {"status": "running", "method": "supervised_dense_retrieval", "signature": signature,
                "data_sha256": data.fingerprints, "trained_on_project_labels": True,
                "config": {"top_k": args.top_k}, "kaggle_recall_at_10": None}
        write_json(info_path, info)
        write_json(args.output_dir / "split.json", prepared["split"])
        cache_signature = {**signature, "data_sha256": data.fingerprints}
        products, _ = cached_embeddings(data.catalog, "item_id", args.embedding_cache / "catalog",
                                         {**cache_signature, "kind": "catalog"},
                                         lambda block: (embeddings("product", block, "item_id", "encode_products_chunk"), {"rows_encoded": len(block)}), 512,
                                         timed_progress("cache_products"))
        started = time.perf_counter()
        for kind in ("validation", "test"):
            selected = rows[kind]
            vectors, _ = cached_embeddings(selected, "query_id", args.embedding_cache / kind,
                                            {**cache_signature, "kind": kind},
                                            lambda block: (embeddings("query", block, "query_id", f"encode_{kind}_chunk"), {"rows_encoded": len(block)}), 512,
                                            timed_progress(f"cache_{kind}"))
            rankings = search_dense(vectors, products, item_ids, args.top_k, 128, args.device, timed_progress(f"search_{kind}"))
            qids = [row["query_id"] for row in selected]
            write_predictions(args.output_dir / f"{kind}_candidates.csv", qids, rankings, set(item_ids), args.top_k)
            if kind == "validation":
                metrics = recall_at_k({row["query_id"]: row["item_id"] for row in selected}, dict(zip(qids, rankings)),
                                      sorted({10, args.top_k} | {50} if args.top_k >= 50 else {10, args.top_k}))
                info["metrics"] = metrics
                write_json(args.output_dir / "metrics.json", metrics)
                print("Supervised dense validation: " + ", ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)
            else:
                write_predictions(args.output_dir / f"{args.student_id}_final.csv", qids,
                                  [ranking[:10] for ranking in rankings], set(item_ids), 10)
        info.update(status="completed", seconds=time.perf_counter() - started,
                    submission_file=f"{args.student_id}_final.csv",
                    output_sha256={path.name: sha256_file(path) for path in sorted(args.output_dir.glob("*"))
                                   if path.is_file() and path.name != "run.json"})
        write_json(info_path, info)
        print(f"Supervised dense predictions completed: {args.output_dir}", flush=True)
        return info

    settings = {key: value for key, value in vars(args).items() if key not in (
        "resume", "output_dir", "data_dir", "ranking_data", "token_cache", "hf_cache", "embedding_cache", "checkpoint", "student_id")}
    signature = {"token_signature": token_signature, "settings": settings,
                 "prepared_sha256": sha256_file(args.ranking_data / "manifest.json"),
                 "objective": "symmetric contrastive CE, in-batch negatives and one hard negative per query"}
    if info_path.exists():
        previous = read_json(info_path)
        if not args.resume or previous["status"] == "completed" or previous["signature"] != signature:
            raise ValueError("Use a new training directory or --resume with matching incomplete settings")
    elif any(args.output_dir.iterdir()):
        raise ValueError("Training output directory must be new")
    info = {"status": "running", "method": "supervised_dual_encoder", "signature": signature,
            "environment": environment_info(), "history": [], "trained_on_project_labels": True}
    info["environment"]["source_sha256"]["supervised_retrieval.py"] = sha256_file(Path(__file__))
    for package in ("torch", "transformers", "tokenizers"):
        info["environment"][package] = importlib.metadata.version(package)
    write_json(info_path, info)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    batches = math.ceil(len(rows["train"]) / args.batch_size)
    total_steps = math.ceil(batches / args.gradient_accumulation) * args.epochs
    warmup = int(total_steps * .1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(step, 1) / max(warmup, 1)
                  if step < warmup else max(0., (total_steps - step) / max(1, total_steps - warmup)))
    scaler = torch.cuda.amp.GradScaler(enabled=args.device == "cuda" and args.precision == "fp16")
    epoch_start, batch_start, step, best_key, history = 0, 0, 0, (-1., -1.), []
    if args.resume:
        state = load_checkpoint(args.output_dir / "last.pt")
        if state["signature"] != signature:
            raise ValueError("Resume checkpoint settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        epoch_start, batch_start, step = state["epoch"], state["next_batch"], state["step"]
        best_key, history = tuple(state["best_key"]), state["history"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state

    def save(epoch, next_batch):
        save_checkpoint(args.output_dir / "last.pt", {"signature": signature, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "next_batch": next_batch, "step": step, "best_key": best_key, "history": history,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda" else []})

    started = time.perf_counter()
    for epoch in range(epoch_start, args.epochs):
        indices = list(range(len(rows["train"])))
        random.Random(args.seed + epoch).shuffle(indices)
        begin = batch_start if epoch == epoch_start else 0
        report = timed_progress(f"retriever_train_epoch_{epoch + 1}")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        recent = []
        for batch in range(begin, batches):
            chosen = indices[batch * args.batch_size:(batch + 1) * args.batch_size]
            selected = [rows["train"][index] for index in chosen]
            gold = [row["item_id"] for row in selected]
            negatives = []
            for index, row in zip(chosen, selected):
                pool = [item for item in candidates["train"][index][:50] if item != row["item_id"]]
                negatives.append(random.Random(args.seed + epoch * 1000003 + index).choice(pool))
            q_inputs = single_inputs(tokens, "query", [row["query_id"] for row in selected], args.device)
            d_inputs = single_inputs(tokens, "product", gold + negatives, args.device)
            with mixed_precision(args.device, args.precision):
                q_vectors = model(q_inputs, args.encoder_chunk)
                d_vectors = model(d_inputs, args.encoder_chunk)
                loss = contrastive_loss(q_vectors, d_vectors, gold, gold + negatives, args.temperature)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite contrastive loss")
            segment = min(args.gradient_accumulation, batches - batch // args.gradient_accumulation * args.gradient_accumulation)
            scaler.scale(loss / segment).backward()
            recent.append(float(loss.detach()))
            update = (batch + 1) % args.gradient_accumulation == 0 or batch + 1 == batches or args.warmup_only
            if update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if not args.warmup_only and step % args.save_every_steps == 0:
                    save(epoch, batch + 1)
                    print(f"Retriever checkpoint saved: step={step}", flush=True)
            if args.warmup_only:
                info.update(status="completed", warmup_only=True, loss=float(loss.detach()))
                write_json(info_path, info)
                print("Supervised retriever warmup passed: independent encoders, contrastive loss and backbone update.", flush=True)
                return info
            if (batch + 1) % 20 == 0 or batch + 1 == batches:
                report(batch + 1 - begin, batches - begin)
                print(f"contrastive_loss={np.mean(recent[-20:]):.6f}", flush=True)
        save(epoch, batches)
        products = embeddings("product", data.catalog, "item_id", "validate_encode_products")
        queries = embeddings("query", rows["validation"], "query_id", "validate_encode_queries")
        rankings = search_dense(queries, products, item_ids, args.top_k, 128, args.device, timed_progress("validate_retrieval"))
        qids = [row["query_id"] for row in rows["validation"]]
        metrics = recall_at_k({row["query_id"]: row["item_id"] for row in rows["validation"]}, dict(zip(qids, rankings)),
                              sorted({10, args.top_k} | {50} if args.top_k >= 50 else {10, args.top_k}))
        history.append({"epoch": epoch + 1, **metrics})
        print("Trained retriever validation: " + ", ".join(f"{k}={v:.6f}" for k, v in metrics.items()), flush=True)
        key = (metrics[f"recall@{args.top_k}"], metrics["recall@10"])
        if key > best_key:
            best_key = key
            save_checkpoint(args.output_dir / "best.pt", {"model": model.state_dict(), "signature": signature,
                            "epoch": epoch + 1, "validation_metrics": metrics, "encoder_origin": enc})
            write_predictions(args.output_dir / "best_validation_candidates.csv", qids, rankings, set(item_ids), args.top_k)
        save(epoch + 1, 0)
        info.update(history=history, best_candidate_recall=best_key[0], seconds=time.perf_counter() - started)
        write_json(info_path, info)
    info.update(status="completed", history=history, best_candidate_recall=best_key[0], seconds=time.perf_counter() - started)
    write_json(info_path, info)
    print("Supervised retriever training completed. Next: --mode predict with a NEW output directory.", flush=True)
    return info


if __name__ == "__main__":
    run(parser().parse_args())
