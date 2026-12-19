"""Local transformer embeddings, resumable caches, and exact cosine search.

Only model/tokenizer files are downloaded. Review text never goes to a hosted
inference service. Cache files contain vectors and IDs, not raw review text.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .bm25 import stable_top_k
from .data import make_split, read_json, sha256_file, write_json
from .text import normalize_text, product_text

DENSE_VERSION = 1
DEFAULT_MODEL = "facebook/contriever"
DEFAULT_REVISION = "2bd46a25019aeea091fd42d1f0fd4801675cf699"
MODEL_SOURCE = "https://github.com/facebookresearch/contriever#pre-trained-models"
SAGEMAKER_HF_CACHE = Path("/home/ec2-user/SageMaker/hf")


def default_hf_cache() -> Path:
    """Writable Hugging Face cache: $HF_CACHE_DIR, else the SageMaker path, else artifacts/hf."""
    configured = os.environ.get("HF_CACHE_DIR")
    if configured:
        return Path(configured)
    if SAGEMAKER_HF_CACHE.parent.is_dir():
        return SAGEMAKER_HF_CACHE
    return Path(__file__).resolve().parent.parent / "artifacts" / "hf"


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite 2D matrix")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def masked_mean_pool(hidden, attention_mask):
    # Pool in float32 even when the transformer uses mixed precision.
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * mask).float().sum(dim=1) / mask.float().sum(dim=1).clamp(min=1)


def combine_review_vectors(vectors: np.ndarray, nonempty: np.ndarray) -> np.ndarray:
    if vectors.ndim != 3 or vectors.shape[1] != 5 or nonempty.shape != vectors.shape[:2]:
        raise ValueError("Expected five vectors and five presence flags per query")
    normalized = normalize_vectors(vectors.reshape(-1, vectors.shape[-1])).reshape(vectors.shape)
    return normalize_vectors((normalized * nonempty[:, :, None]).sum(axis=1) /
                             np.maximum(nonempty.sum(axis=1, keepdims=True), 1))


def verified_split(train: list[dict], train_sha256: str, path: Path | None,
                   seed: int, validation_fraction: float) -> dict:
    if path is None:
        return {**make_split(train, validation_fraction, seed), "train_gold_sha256": train_sha256}
    split = read_json(path)
    if split.get("train_gold_sha256") != train_sha256:
        raise ValueError("BM25 split fingerprint does not match train_gold.json")
    if split.get("seed") != seed or split.get("validation_fraction") != validation_fraction:
        raise ValueError("Seed/fraction differ from the supplied BM25 split")
    train_ids, valid_ids = split["train_query_ids"], split["validation_query_ids"]
    all_ids = {row["query_id"] for row in train}
    if (not train_ids or not valid_ids or len(set(train_ids)) != len(train_ids)
            or len(set(valid_ids)) != len(valid_ids) or set(train_ids) & set(valid_ids)
            or set(train_ids) | set(valid_ids) != all_ids):
        raise ValueError("Split must be a complete, disjoint partition of training query IDs")
    by_id = {row["query_id"]: row for row in train}
    if {by_id[qid]["item_id"] for qid in train_ids} & {by_id[qid]["item_id"] for qid in valid_ids}:
        raise ValueError("Split leaks gold products between training and validation")
    return split


def configure_local_hf(cache_dir: Path) -> None:
    # Set these before importing Hugging Face libraries. No inference APIs used.
    os.environ["HF_HOME"] = str(cache_dir.resolve())
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


class TextEncoder:
    def __init__(self, model_name: str, revision: str, device: str, precision: str,
                 hf_cache: Path, batch_size: int = 32):
        configure_local_hf(hf_cache)
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Choose the GPU kernel; CPU is only for explicit --device cpu tests.")
        if precision == "fp16" and device != "cuda":
            raise ValueError("fp16 encoding requires CUDA; use --precision fp32 on CPU")
        self.device, self.precision, self.batch_size = device, precision, batch_size
        model_cache = str(hf_cache.resolve() / "hub")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision,
                                                        cache_dir=model_cache, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_name, revision=revision,
                                                cache_dir=model_cache, trust_remote_code=False)
        self.model.to(device).eval()
        self.dimension = self.model.config.hidden_size
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        print(f"Encoder ready: {model_name}; device={device}; precision={precision}; dim={self.dimension}", flush=True)

    def encode_texts(self, texts: list[str], max_length: int) -> tuple[np.ndarray, dict]:
        import torch

        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        present = [position for position, text in enumerate(texts) if text.strip()]
        at_limit = 0
        for start in range(0, len(present), self.batch_size):
            positions = present[start:start + self.batch_size]
            inputs = self.tokenizer([texts[position] for position in positions], padding=True,
                                    truncation=True, max_length=max_length, return_tensors="pt")
            at_limit += int((inputs["attention_mask"].sum(dim=1) == max_length).sum().item())
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if self.precision == "fp16" else nullcontext()
            with torch.inference_mode(), autocast:
                hidden = self.model(**inputs).last_hidden_state
                pooled = masked_mean_pool(hidden, inputs["attention_mask"])
            result[positions] = pooled.float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite encoder output; retry with --precision fp32 and a separate cache directory")
        return result, {"texts": len(texts), "empty_texts": len(texts) - len(present),
                        "inputs_at_length_limit": at_limit}

    def encode_products(self, records: list[dict], max_length: int) -> tuple[np.ndarray, dict]:
        vectors, diagnostic = self.encode_texts([normalize_text(product_text(row)) for row in records], max_length)
        return normalize_vectors(vectors), diagnostic

    def encode_queries(self, records: list[dict], max_length: int) -> tuple[np.ndarray, dict]:
        texts = [normalize_text(review["text"]) for row in records for review in row["reviews"]]
        present = np.array([bool(text.strip()) for text in texts]).reshape(len(records), 5)
        vectors, diagnostic = self.encode_texts(texts, max_length)
        return combine_review_vectors(vectors.reshape(len(records), 5, self.dimension), present), diagnostic


def cached_embeddings(records: list[dict], id_field: str, directory: Path, signature: dict,
                      encode, shard_size: int = 256, progress=None) -> tuple[np.ndarray, dict]:
    """Commit completed shards atomically; retry reuses only verified shards.

    signature must include source-file hash and encoder settings. IDs also bind
    each shard to its exact ordered rows. Changing shard size needs a new cache.
    """
    if not records or shard_size < 1:
        raise ValueError("Cannot encode an empty record list or invalid shard size")
    directory.mkdir(parents=True, exist_ok=True)
    shared = {"signature": signature, "shard_size": shard_size}
    header = directory / "cache.json"
    if header.exists():
        if read_json(header) != shared:
            raise ValueError("Embedding cache settings/data changed; choose a new --cache-dir")
    else:
        write_json(header, shared)
    chunks, reused, diagnostics = [], 0, {}
    for start in range(0, len(records), shard_size):
        rows = records[start:start + shard_size]
        ids = [row[id_field] for row in rows]
        ids_hash = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode("utf-8")).hexdigest()
        vectors_path = directory / f"{start:08d}.npy"
        metadata_path = directory / f"{start:08d}.json"
        if metadata_path.exists():
            metadata = read_json(metadata_path)
            if metadata["ids_sha256"] != ids_hash or metadata["rows"] != len(rows):
                raise ValueError("Cache shard row IDs changed; choose a new cache directory")
            if not vectors_path.exists() or sha256_file(vectors_path) != metadata["vectors_sha256"]:
                raise ValueError("Cache shard checksum failed; remove the damaged shard .json and .npy before retrying")
            vectors = np.load(vectors_path, allow_pickle=False)
            reused += len(rows)
        else:
            vectors, info = encode(rows)
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(rows) or not np.isfinite(vectors).all():
                raise ValueError("Encoder returned invalid embedding rows")
            temporary = directory / f"{start:08d}.tmp.npy"
            np.save(temporary, vectors, allow_pickle=False)
            temporary.replace(vectors_path)
            metadata = {"ids_sha256": ids_hash, "rows": len(rows), "dimensions": vectors.shape[1],
                        "vectors_sha256": sha256_file(vectors_path), "diagnostics": info}
            write_json(metadata_path, metadata)
        if vectors.shape != (len(rows), metadata["dimensions"]) or not np.isfinite(vectors).all():
            raise ValueError("Cached embedding dimensions or values are invalid")
        for key, value in metadata["diagnostics"].items():
            diagnostics[key] = diagnostics.get(key, 0) + value
        chunks.append(vectors)
        if progress:
            progress(min(start + shard_size, len(records)), len(records))
    return np.concatenate(chunks), {"rows": len(records), "reused_rows": reused, **diagnostics}


def search_dense(query_vectors: np.ndarray, product_vectors: np.ndarray, item_ids: list[str],
                 top_k: int = 100, batch_size: int = 128, device: str = "cuda", progress=None) -> list[list[str]]:
    import torch

    if (product_vectors.ndim != 2 or query_vectors.ndim != 2
            or query_vectors.shape[1] != product_vectors.shape[1]
            or len(product_vectors) != len(item_ids) or len(set(item_ids)) != len(item_ids)
            or not 1 <= top_k <= len(item_ids) or batch_size < 1):
        raise ValueError("Invalid dense search dimensions, IDs or cutoffs")
    if not np.isfinite(query_vectors).all() or not np.isfinite(product_vectors).all():
        raise ValueError("Search vectors must be finite")
    products = torch.as_tensor(np.asarray(product_vectors, dtype=np.float32), device=device)
    rankings = []
    with torch.inference_mode():
        for start in range(0, len(query_vectors), batch_size):
            queries = torch.as_tensor(np.asarray(query_vectors[start:start + batch_size], dtype=np.float32), device=device)
            # Exact float32 inner products; vectors are L2-normalized before search.
            scores = (queries @ products.T).cpu().numpy()
            for row in scores:
                rankings.append([item_ids[position] for position in stable_top_k(row, top_k)])
            if progress:
                progress(min(start + batch_size, len(query_vectors)), len(query_vectors))
    return rankings


def timed_progress(stage: str):
    started, last = time.perf_counter(), [-1, 0.0]

    def report(done: int, total: int):
        elapsed = time.perf_counter() - started
        percent = int(100 * done / max(total, 1))
        if percent != last[0] or elapsed - last[1] >= 30 or done == total:
            eta = elapsed * (total - done) / max(done, 1)
            print(f"{stage}: {done}/{total} ({percent}%) elapsed={elapsed / 60:.1f}m ETA~{eta / 60:.1f}m", flush=True)
            last[:] = [percent, elapsed]
    return report
