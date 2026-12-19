"""New hard-negative pools from supervised retrieval; keep the original split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.data import read_json, sha256_file, write_json
from src.dense import default_hf_cache
from src.bm25 import BM25Index
from src.dense import cached_embeddings, search_dense, timed_progress
from src.dual_encoder import DualEncoder, encode_records
from src.evaluation import recall_at_k, write_predictions
from src.ranking import load_checkpoint, read_candidates
from src.reproducibility import seed_everything
from rerank_supervised import weighted_candidates
from train_ranker import load_inputs


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ranking-data", type=Path, default=Path("artifacts/ranking_data"))
    p.add_argument("--new-dense-run", type=Path, default=Path("artifacts/dense_supervised"))
    p.add_argument("--bm25-run", type=Path, default=Path("artifacts/bm25_baseline"))
    p.add_argument("--old-dense-run", type=Path, default=Path("artifacts/dense_baseline"))
    p.add_argument("--old-dense-cache", type=Path, default=Path("artifacts/dense_cache"))
    p.add_argument("--bm25-index", type=Path, default=Path("artifacts/bm25_index"))
    p.add_argument("--validated-pool", type=Path, default=Path("artifacts/rerank_supervised"))
    p.add_argument("--retriever-checkpoint", type=Path, default=Path("artifacts/retriever_training/best.pt"))
    p.add_argument("--token-cache", type=Path, default=Path("artifacts/retriever_tokens"))
    p.add_argument("--embedding-cache", type=Path, default=Path("artifacts/supervised_dense_cache"))
    p.add_argument("--hf-cache", type=Path, default=default_hf_cache())
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ranking_adapted_data"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--allow-small-data", action="store_true")
    return p


def prepare(args, model_factory=None, tokenizer_factory=None):
    seed_everything(42)
    new_source = read_json(args.new_dense_run / "run.json")
    if new_source["status"] != "completed" or not new_source.get("trained_on_project_labels"):
        raise ValueError("Complete the supervised retrieval prediction stage first")
    token_signature = new_source["signature"]["token_signature"]
    # Reuse the exact new-retriever token cache, not the old ranker token cache.
    args.query_budget = token_signature["query_budget"]
    args.product_budget = token_signature["product_budget"]
    data, parent, rows, parent_candidates, tokens, loaded_token_signature = load_inputs(args, tokenizer_factory)
    if loaded_token_signature != token_signature or new_source["data_sha256"] != data.fingerprints:
        raise ValueError("New retrieval token/data fingerprints differ")
    checkpoint_hash = sha256_file(args.retriever_checkpoint)
    if checkpoint_hash != new_source["signature"]["checkpoint_sha256"]:
        raise ValueError("Retriever checkpoint differs from the completed new dense run")
    pool = read_json(args.validated_pool / "run.json")
    if not pool.get("validation_complete"):
        raise ValueError("Validate the new retrieval pool before adapting the ranker")
    weights = pool["selected_candidate_weights"]
    depth = pool["signature"]["candidate_k"]
    folders = [args.bm25_run, args.old_dense_run, args.new_dense_run]
    sources = [read_json(folder / "run.json") for folder in folders]
    source_hashes = [sha256_file(folder / "run.json") for folder in folders]
    if source_hashes != pool["signature"]["sources"]:
        raise ValueError("Retrieval runs changed after the pool validation")
    for folder, source in zip(folders, sources):
        if source["status"] != "completed" or source["data_sha256"] != data.fingerprints:
            raise ValueError("Retrieval source is incomplete or uses other data")
        if read_json(folder / "split.json") != parent["split"]:
            raise ValueError("Retrieval split differs from original ranker split")
    signature = {"data_sha256": data.fingerprints, "encoder": parent["signature"]["encoder"],
                 "candidate_k": depth, "rerank_k": depth, "candidate_weights": weights,
                 "retrieval_sources": source_hashes, "retriever_checkpoint_sha256": checkpoint_hash,
                 "training_negative_pool": "same three-way RRF weights as validation/test; training queries only"}
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        old = read_json(manifest_path)
        if old["status"] == "completed":
            raise ValueError("Adaptation candidates already completed; proceed to training")
        if old["signature"] != signature:
            raise ValueError("Incomplete preparation settings differ; choose a new output directory")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Preparation output must be new/empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "signature": signature, "split": parent["split"],
                "parent_preparation_sha256": sha256_file(args.ranking_data / "manifest.json"),
                "training_queries": len(rows["train"]), "validation_queries": len(rows["validation"])}
    write_json(manifest_path, manifest)
    write_json(args.output_dir / "split.json", parent["split"])
    item_ids = tokens.item_ids
    catalog_ids = set(item_ids)
    for kind in ("validation", "test"):
        identifiers = [row["query_id"] for row in rows[kind]]
        source_lists = []
        for folder, source in zip(folders, sources):
            filename = f"{kind}_candidates.csv"
            if sha256_file(folder / filename) != source["output_sha256"][filename]:
                raise ValueError("Retrieval candidate checksum mismatch")
            source_lists.append(read_candidates(folder / filename, identifiers, catalog_ids))
        fused = weighted_candidates(source_lists, weights, item_ids, depth)
        write_predictions(args.output_dir / f"{kind}_candidates.csv", identifiers, fused, catalog_ids, depth)
        if kind == "validation":
            coverage = recall_at_k({row["query_id"]: row["item_id"] for row in rows[kind]},
                                   dict(zip(identifiers, fused)), (10, depth))
            print("Adaptation pool validation: " + ", ".join(f"{k}={v:.6f}" for k, v in coverage.items()), flush=True)
            manifest["candidate_validation"] = coverage
    cache_signature = {**new_source["signature"], "data_sha256": data.fingerprints}
    header = read_json(args.embedding_cache / "catalog" / "cache.json")

    def missing(_):
        raise ValueError("A required original/supervised dense cache is incomplete; restore the completed baseline caches")

    products, _ = cached_embeddings(data.catalog, "item_id", args.embedding_cache / "catalog",
                                     {**cache_signature, "kind": "catalog"}, missing, header["shard_size"],
                                     timed_progress("load_supervised_catalog"))
    model = [None]

    def encode(block):
        if model[0] is None:
            state = load_checkpoint(args.retriever_checkpoint)
            enc = parent["signature"]["encoder"]
            model[0] = (model_factory() if model_factory else DualEncoder(enc["model_name"], enc["revision"], args.hf_cache)).to(args.device)
            model[0].load_state_dict(state["model"])
            del state
        vectors = encode_records(model[0], tokens, "query", block, "query_id", args.device,
                                  new_source["signature"]["precision"], args.batch_size)
        return vectors, {"rows_encoded": len(block)}

    training_vectors, _ = cached_embeddings(rows["train"], "query_id", args.embedding_cache / "ranker_adaptation_train",
                         {**cache_signature, "kind": "ranker_adaptation_train",
                          "training_query_ids": parent["split"]["train_query_ids"]},
                         encode, 512, timed_progress("encode_adaptation_training"))
    dense_train = search_dense(training_vectors, products, item_ids, depth, 128, args.device,
                               timed_progress("retrieve_adaptation_training"))
    # Recreate the same three retrieval sources and weights on training queries.
    # Existing old dense embeddings are reused; no old encoder rerun is needed.
    old_enc = sources[1]["encoder"]
    old_catalog_header = read_json(args.old_dense_cache / "catalog" / "cache.json")
    old_products, _ = cached_embeddings(data.catalog, "item_id", args.old_dense_cache / "catalog",
        {**old_enc, "kind": "catalog", "source_sha256": data.fingerprints["catalog.json"]},
        missing, old_catalog_header["shard_size"], timed_progress("load_original_catalog"))
    train_ids_hash = hashlib.sha256(json.dumps(parent["split"]["train_query_ids"]).encode()).hexdigest()
    old_train_header = read_json(args.old_dense_cache / "ranking_train" / "cache.json")
    old_train, _ = cached_embeddings(rows["train"], "query_id", args.old_dense_cache / "ranking_train",
        {**old_enc, "kind": "ranking_train", "source_sha256": data.fingerprints["train_gold.json"],
         "training_ids_sha256": train_ids_hash}, missing, old_train_header["shard_size"],
        timed_progress("load_original_training_queries"))
    old_dense_train = search_dense(old_train, old_products, item_ids, depth, 128, args.device,
                                   timed_progress("retrieve_original_training"))
    cfg = sources[0]["config"]
    bm25_signature = BM25Index.signature_for(data.fingerprints["catalog.json"], cfg["k1"], cfg["b"], cfg["title_repeat"])
    bm25 = BM25Index.load(args.bm25_index, bm25_signature)
    if bm25.item_ids != item_ids:
        raise ValueError("BM25 catalog order differs")
    lexical, _ = bm25.search(rows["train"], depth, 32, cfg["query_term_frequency"], timed_progress("retrieve_bm25_training"))
    fused_train = weighted_candidates([lexical, old_dense_train, dense_train], weights, item_ids, depth)
    write_predictions(args.output_dir / "train_candidates.csv", parent["split"]["train_query_ids"],
                      fused_train, catalog_ids, depth)
    manifest.update(status="completed", output_sha256={path.name: sha256_file(path)
                    for path in sorted(args.output_dir.glob("*")) if path.is_file() and path.name != "manifest.json"})
    write_json(manifest_path, manifest)
    print(f"Ranker adaptation preparation completed: {args.output_dir}", flush=True)
    return manifest


if __name__ == "__main__":
    prepare(parser().parse_args())
