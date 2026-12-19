"""Exact BM25 with a cached sparse term/document matrix and batched queries.

Uses positive Robertson/Lucene IDF. Repeated query tokens are binary by default.
Ties, including all-zero queries, resolve by the original catalog row order.
"""
from __future__ import annotations

from array import array
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .data import read_json, sha256_file, write_json
from .text import TEXT_VERSION, product_text, query_text, tokenize

INDEX_VERSION = 1


def stable_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    if not 1 <= k <= len(scores):
        raise ValueError("top_k must be between 1 and the catalog size")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval score")
    if k == len(scores):
        candidates = np.arange(len(scores))
    else:
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        better = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)[:k - len(better)]
        candidates = np.concatenate((better, tied))
    return candidates[np.lexsort((candidates, -scores[candidates]))]


class BM25Index:
    def __init__(self, item_ids: list[str], vocabulary: dict[str, int], weights, signature: dict, statistics: dict):
        self.item_ids = item_ids
        self.vocabulary = vocabulary
        self.weights = weights
        self.signature = signature
        self.statistics = statistics

    @staticmethod
    def signature_for(catalog_sha256: str, k1: float, b: float, title_repeat: int) -> dict:
        if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")
        if title_repeat < 1:
            raise ValueError("title_repeat must be positive")
        return {
            "index_version": INDEX_VERSION,
            "text_version": TEXT_VERSION,
            "catalog_sha256": catalog_sha256,
            "k1": k1,
            "b": b,
            "title_repeat": title_repeat,
            "idf": "log(1 + (N - df + 0.5) / (df + 0.5))",
            "tie_break": "original catalog row order",
        }

    @classmethod
    def build(cls, catalog: list[dict], signature: dict, progress=None):
        vocabulary = {}
        term_rows, doc_columns, frequencies = array("i"), array("i"), array("f")
        lengths = np.zeros(len(catalog), dtype=np.float32)
        for position, product in enumerate(catalog):
            tokens = tokenize(product_text(product, signature["title_repeat"]))
            lengths[position] = len(tokens)
            for term, frequency in Counter(tokens).items():
                term_id = vocabulary.setdefault(term, len(vocabulary))
                term_rows.append(term_id)
                doc_columns.append(position)
                frequencies.append(frequency)
            if progress and ((position + 1) % 5000 == 0 or position + 1 == len(catalog)):
                progress(position + 1, len(catalog))
        term_rows_np = np.frombuffer(term_rows, dtype=np.int32)
        doc_columns_np = np.frombuffer(doc_columns, dtype=np.int32)
        tf = np.frombuffer(frequencies, dtype=np.float32)
        df = np.bincount(term_rows_np, minlength=len(vocabulary))
        average_length = float(lengths.mean())
        idf = np.log1p((len(catalog) - df + 0.5) / (df + 0.5)).astype(np.float32)
        k1, b = signature["k1"], signature["b"]
        denominator = tf + k1 * (1 - b + b * lengths[doc_columns_np] / max(average_length, 1e-12))
        values = idf[term_rows_np] * (tf * (k1 + 1) / denominator)
        weights = sparse.coo_matrix(
            (values, (term_rows_np, doc_columns_np)),
            shape=(len(vocabulary), len(catalog)), dtype=np.float32,
        ).tocsr()
        weights.sort_indices()
        return cls([row["item_id"] for row in catalog], vocabulary, weights, signature, {
            "documents": len(catalog), "vocabulary_size": len(vocabulary),
            "nonzero_term_document_pairs": int(weights.nnz),
            "average_document_tokens": average_length,
            "empty_documents": int((lengths == 0).sum()),
        })

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        weights_path = directory / "weights.npz"
        temporary = directory / "weights.tmp.npz"
        sparse.save_npz(temporary, self.weights)
        temporary.replace(weights_path)
        write_json(directory / "index.json", {
            "signature": self.signature,
            "statistics": self.statistics,
            "item_ids": self.item_ids,
            "vocabulary": self.vocabulary,
            "weights_sha256": sha256_file(weights_path),
        })

    @classmethod
    def load(cls, directory: Path, expected_signature: dict):
        metadata = read_json(directory / "index.json")
        if metadata["signature"] != expected_signature:
            raise ValueError("Index data/settings changed; use another index directory or --rebuild-index")
        if sha256_file(directory / "weights.npz") != metadata["weights_sha256"]:
            raise ValueError("Cached index checksum failed; rebuild the index")
        weights = sparse.load_npz(directory / "weights.npz").tocsr()
        if weights.shape != (len(metadata["vocabulary"]), len(metadata["item_ids"])):
            raise ValueError("Cached index shape is invalid")
        return cls(metadata["item_ids"], metadata["vocabulary"], weights,
                   metadata["signature"], metadata["statistics"])

    def search(self, queries: list[dict], top_k: int = 100, batch_size: int = 32,
               query_term_frequency: str = "binary", progress=None) -> tuple[list[list[str]], dict]:
        if not 1 <= top_k <= len(self.item_ids) or batch_size < 1:
            raise ValueError("Invalid retrieval top_k or batch_size")
        if query_term_frequency not in ("binary", "count"):
            raise ValueError("query_term_frequency must be binary or count")
        rankings = []
        no_vocabulary_overlap = 0
        zero_score_top10_slots = 0
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            rows, columns, values = [], [], []
            for position, query in enumerate(batch):
                known = [(self.vocabulary[term], count) for term, count in Counter(tokenize(query_text(query))).items()
                         if term in self.vocabulary]
                no_vocabulary_overlap += not known
                for term_id, count in known:
                    rows.append(position)
                    columns.append(term_id)
                    values.append(1 if query_term_frequency == "binary" else count)
            query_matrix = sparse.csr_matrix(
                (values, (rows, columns)), shape=(len(batch), len(self.vocabulary)), dtype=np.float32,
            )
            score_batch = (query_matrix @ self.weights).toarray()
            for scores in score_batch:
                positions = stable_top_k(scores, top_k)
                rankings.append([self.item_ids[position] for position in positions])
                zero_score_top10_slots += int((scores[positions[:10]] == 0).sum())
            if progress:
                progress(min(start + batch_size, len(queries)), len(queries))
        return rankings, {
            "queries": len(queries),
            "queries_without_vocabulary_overlap": int(no_vocabulary_overlap),
            "zero_score_top10_slots": zero_score_top10_slots,
        }
