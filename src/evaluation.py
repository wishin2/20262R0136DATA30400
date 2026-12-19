"""Single-gold Recall@K and strict official CSV validation."""
from __future__ import annotations

import csv
from pathlib import Path


def prediction_columns(top_k: int) -> list[str]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    return ["query_id"] + [f"item_id_{rank}" for rank in range(1, top_k + 1)]


def check_rankings(query_ids: list[str], rankings: list[list[str]], catalog_ids: set[str], top_k: int) -> None:
    if len(query_ids) != len(rankings) or len(set(query_ids)) != len(query_ids):
        raise ValueError("Prediction counts or query IDs are invalid")
    for position, ranking in enumerate(rankings):
        if len(ranking) != top_k:
            raise ValueError(f"Prediction {position} must have exactly {top_k} products")
        if len(set(ranking)) != top_k:
            raise ValueError(f"Prediction {position} contains duplicate products")
        if any(item_id not in catalog_ids for item_id in ranking):
            raise ValueError(f"Prediction {position} contains an unknown product")


def recall_at_k(gold: dict[str, str], predictions: dict[str, list[str]], ks=(10,)) -> dict[str, float]:
    if not gold or set(gold) != set(predictions):
        raise ValueError("Gold and prediction query IDs must match exactly and be nonempty")
    for k in ks:
        if k < 1 or any(len(ranking) < k for ranking in predictions.values()):
            raise ValueError("Recall cutoff exceeds a prediction list or is invalid")
    for ranking in predictions.values():
        if len(set(ranking)) != len(ranking):
            raise ValueError("Duplicate products in ranking")
    return {
        f"recall@{k}": sum(item_id in predictions[qid][:k] for qid, item_id in gold.items()) / len(gold)
        for k in ks
    }


def write_predictions(path: Path, query_ids: list[str], rankings: list[list[str]], catalog_ids: set[str], top_k: int) -> None:
    check_rankings(query_ids, rankings, catalog_ids, top_k)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(prediction_columns(top_k))
        writer.writerows([qid] + ranking for qid, ranking in zip(query_ids, rankings))
    temporary.replace(path)
    validate_prediction_file(path, query_ids, catalog_ids, top_k)


def validate_prediction_file(path: Path, expected_query_ids: list[str], catalog_ids: set[str], top_k: int = 10) -> dict:
    columns = prediction_columns(top_k)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != columns:
            raise ValueError("CSV header differs from the required prediction columns")
        query_ids, rankings = [], []
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise ValueError(f"CSV line {line_number} has the wrong column count")
            query_ids.append(row[0])
            rankings.append(row[1:])
    if query_ids != expected_query_ids:
        raise ValueError("CSV query IDs, count or order differ from the supplied queries")
    check_rankings(query_ids, rankings, catalog_ids, top_k)
    return {"rows": len(query_ids), "products_per_query": top_k, "valid": True}
