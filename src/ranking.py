"""Candidate fusion and reusable token inputs. Never log raw review text."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

from .data import read_json, sha256_file, write_json
from .evaluation import prediction_columns, validate_prediction_file
from .text import normalize_text, product_text

RANKING_VERSION = 1


def read_candidates(path: Path, query_ids: list[str], catalog_ids: set[str]) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), None)
    if header is None or len(header) < 11 or header != prediction_columns(len(header) - 1):
        raise ValueError("Invalid candidate CSV header")
    validate_prediction_file(path, query_ids, catalog_ids, len(header) - 1)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        next(reader)
        return [row[1:] for row in reader]


def fuse_candidates(bm25: list[list[str]], dense: list[list[str]], item_ids: list[str],
                    top_k: int = 100, rrf_constant: float = 60.0) -> list[list[str]]:
    if len(bm25) != len(dense) or top_k < 10 or rrf_constant <= 0:
        raise ValueError("Invalid candidate fusion parameters")
    order = {item_id: i for i, item_id in enumerate(item_ids)}
    fused = []
    for lexical, semantic in zip(bm25, dense):
        scores = {}
        for ranking in (lexical, semantic):
            if len(ranking) != len(set(ranking)) or any(item not in order for item in ranking):
                raise ValueError("Candidate list has duplicates or unknown products")
            for rank, item in enumerate(ranking, start=1):
                scores[item] = scores.get(item, 0.) + .5 / (rrf_constant + rank)
        if len(scores) < top_k:
            raise ValueError("Candidate union is smaller than requested top_k")
        fused.append(sorted(scores, key=lambda item: (-scores[item], order[item]))[:top_k])
    return fused


def sample_group(gold: str, candidates: list[str], item_ids: list[str], seed: int,
                 hard_negatives: int = 3, random_negatives: int = 1) -> tuple[list[str], int]:
    rng = random.Random(seed)
    pool = [item for item in candidates if item != gold]
    if len(pool) < hard_negatives or len(set(pool)) != len(pool):
        raise ValueError("Not enough distinct hard negatives")
    negatives = rng.sample(pool, hard_negatives)
    used = {gold, *negatives}
    if len(item_ids) - len(used) < random_negatives:
        raise ValueError("Not enough catalog products for random negatives")
    while len(negatives) < hard_negatives + random_negatives:
        item = item_ids[rng.randrange(len(item_ids))]
        if item not in used:
            negatives.append(item)
            used.add(item)
    group = [gold] + negatives
    rng.shuffle(group)
    return group, group.index(gold)


def save_array_bundle(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


class TokenStore:
    """Reusable fixed-budget query/product tokens, not concatenated pair caches."""
    def __init__(self, products, queries, product_lengths, query_lengths, item_ids, query_ids,
                 cls_token_id, sep_token_id, pad_token_id):
        self.products, self.queries = products, queries
        self.product_lengths, self.query_lengths = product_lengths, query_lengths
        self.item_ids, self.query_ids = item_ids, query_ids
        self.item_index = {item: i for i, item in enumerate(item_ids)}
        self.query_index = {qid: i for i, qid in enumerate(query_ids)}
        self.cls_token_id, self.sep_token_id, self.pad_token_id = cls_token_id, sep_token_id, pad_token_id

    @classmethod
    def build(cls, catalog, queries, tokenizer, query_budget=192, product_budget=160, progress=None):
        if query_budget < 9 or product_budget < 1 or query_budget + product_budget + 3 > 512:
            raise ValueError("Invalid cross-encoder token budgets")
        if any(token is None for token in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)):
            raise ValueError("Tokenizer must supply CLS/SEP/PAD tokens")
        products = np.zeros((len(catalog), product_budget), dtype=np.int32)
        query_tokens = np.zeros((len(queries), query_budget), dtype=np.int32)
        product_lengths = np.zeros(len(catalog), dtype=np.int32)
        query_lengths = np.zeros(len(queries), dtype=np.int32)
        for start in range(0, len(catalog), 256):
            rows = catalog[start:start + 256]
            encoded = tokenizer([normalize_text(product_text(row)) for row in rows],
                                add_special_tokens=False, truncation=True, max_length=product_budget)["input_ids"]
            for j, ids in enumerate(encoded, start):
                products[j, :len(ids)] = ids
                product_lengths[j] = len(ids)
            if progress:
                progress(min(start + 256, len(catalog)), len(catalog) + len(queries))
        # Four explicit separators reserve room for all five reviews.
        usable = query_budget - 4
        quotas = [usable // 5 + (i < usable % 5) for i in range(5)]
        for start in range(0, len(queries), 256):
            rows = queries[start:start + 256]
            texts = [normalize_text(review["text"]) for row in rows for review in row["reviews"]]
            encoded = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max(quotas))["input_ids"]
            for offset in range(len(rows)):
                combined = []
                for review in range(5):
                    if review:
                        combined.append(tokenizer.sep_token_id)
                    combined.extend(encoded[5 * offset + review][:quotas[review]])
                query_tokens[start + offset, :len(combined)] = combined
                query_lengths[start + offset] = len(combined)
            if progress:
                progress(len(catalog) + min(start + 256, len(queries)), len(catalog) + len(queries))
        return cls(products, query_tokens, product_lengths, query_lengths,
                   [row["item_id"] for row in catalog], [row["query_id"] for row in queries],
                   tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)

    def save(self, directory: Path, signature: dict):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "tokens.npz"
        save_array_bundle(path, {"products": self.products, "queries": self.queries,
                                "product_lengths": self.product_lengths, "query_lengths": self.query_lengths})
        write_json(directory / "tokens.json", {"signature": signature, "sha256": sha256_file(path),
                   "item_ids": self.item_ids, "query_ids": self.query_ids,
                   "cls_token_id": self.cls_token_id, "sep_token_id": self.sep_token_id, "pad_token_id": self.pad_token_id})

    @classmethod
    def load(cls, directory: Path, expected_signature: dict):
        meta = read_json(directory / "tokens.json")
        path = directory / "tokens.npz"
        if meta["signature"] != expected_signature or sha256_file(path) != meta["sha256"]:
            raise ValueError("Token cache data/settings or checksum differ; use a new token-cache directory")
        with np.load(path, allow_pickle=False) as bundle:
            result = cls(bundle["products"], bundle["queries"], bundle["product_lengths"], bundle["query_lengths"],
                         meta["item_ids"], meta["query_ids"], meta["cls_token_id"], meta["sep_token_id"], meta["pad_token_id"])
        if (len(result.products) != len(result.item_ids) or len(result.queries) != len(result.query_ids)
                or len(set(result.item_ids)) != len(result.item_ids) or len(set(result.query_ids)) != len(result.query_ids)
                or np.any(result.product_lengths > result.products.shape[1])
                or np.any(result.query_lengths > result.queries.shape[1])):
            raise ValueError("Invalid token cache dimensions/IDs")
        return result

    def pairs(self, query_ids: list[str], item_ids: list[str], device: str):
        import torch
        if not query_ids or len(query_ids) != len(item_ids):
            raise ValueError("Pair IDs must be nonempty and have equal lengths")
        rows, segments = [], []
        for qid, item in zip(query_ids, item_ids):
            qi, pi = self.query_index[qid], self.item_index[item]
            q = self.queries[qi, :self.query_lengths[qi]].tolist()
            p = self.products[pi, :self.product_lengths[pi]].tolist()
            rows.append([self.cls_token_id] + q + [self.sep_token_id] + p + [self.sep_token_id])
            segments.append([0] * (len(q) + 2) + [1] * (len(p) + 1))
        width = ((max(map(len, rows)) + 7) // 8) * 8
        ids = np.full((len(rows), width), self.pad_token_id, dtype=np.int64)
        mask, types = np.zeros_like(ids), np.zeros_like(ids)
        for i, (row, segment) in enumerate(zip(rows, segments)):
            ids[i, :len(row)], mask[i, :len(row)], types[i, :len(row)] = row, 1, segment
        return {"input_ids": torch.as_tensor(ids, device=device),
                "attention_mask": torch.as_tensor(mask, device=device),
                "token_type_ids": torch.as_tensor(types, device=device)}


def save_checkpoint(path: Path, payload: dict) -> None:
    import torch
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, temporary)
    temporary.replace(path)
    write_json(path.with_suffix(path.suffix + ".sha256.json"), {"sha256": sha256_file(path)})


def load_checkpoint(path: Path):
    import torch
    meta = read_json(path.with_suffix(path.suffix + ".sha256.json"))
    if sha256_file(path) != meta["sha256"]:
        raise ValueError("Checkpoint checksum failed")
    # Only load checkpoints generated by this pipeline, not untrusted downloads.
    return torch.load(path, map_location="cpu", weights_only=False)
