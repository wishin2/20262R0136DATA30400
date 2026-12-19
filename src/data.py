"""Validated dataset loading and product-disjoint validation splits."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectData:
    catalog: list[dict]
    train: list[dict]
    test: list[dict]
    fingerprints: dict[str, str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def validate_records(rows: list[dict], id_field: str, name: str) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name}: expected a nonempty JSON array")
    seen = set()
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{name}: record {position} must be an object")
        identifier = row.get(id_field)
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"{name}: record {position} has an invalid {id_field}")
        if identifier in seen:
            raise ValueError(f"{name}: duplicate {id_field} at record {position}")
        seen.add(identifier)


def validate_queries(rows: list[dict], name: str) -> None:
    validate_records(rows, "query_id", name)
    for position, row in enumerate(rows):
        reviews = row.get("reviews")
        if not isinstance(reviews, list) or len(reviews) != 5:
            raise ValueError(f"{name}: record {position} must contain five reviews")
        for review in reviews:
            if not isinstance(review, dict) or not isinstance(review.get("text"), str):
                raise ValueError(f"{name}: record {position} needs review objects with text strings")


def load_project_data(data_dir: Path, strict_counts: bool = True) -> ProjectData:
    names = ("catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt")
    for name in names:
        if not (data_dir / name).is_file():
            raise FileNotFoundError(f"Required dataset file is missing: {name}")
    catalog, train, test = [read_json(data_dir / name) for name in names[:3]]
    validate_records(catalog, "item_id", "catalog")
    validate_queries(train, "train")
    validate_queries(test, "test")
    if strict_counts and (len(catalog), len(train), len(test)) != (50000, 20000, 19858):
        raise ValueError("Dataset counts differ from the official 50000/20000/19858 records")
    if len(catalog) < 10:
        raise ValueError("At least 10 catalog products are needed for submission")
    catalog_ids = {row["item_id"] for row in catalog}
    for position, row in enumerate(train):
        if row.get("item_id") not in catalog_ids:
            raise ValueError(f"train: unknown gold item at record {position}")
        if not isinstance(row.get("category_path"), str):
            raise ValueError(f"train: missing category_path at record {position}")
    if {row["query_id"] for row in train} & {row["query_id"] for row in test}:
        raise ValueError("Train and test query IDs overlap")
    return ProjectData(catalog, train, test, {name: sha256_file(data_dir / name) for name in names})


def make_split(train: list[dict], validation_fraction: float, seed: int) -> dict:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    product_ids = sorted({row["item_id"] for row in train})
    if len(product_ids) < 2:
        raise ValueError("At least two gold products are needed for validation")
    random.Random(seed).shuffle(product_ids)
    count = min(len(product_ids) - 1, max(1, round(len(product_ids) * validation_fraction)))
    validation_products = set(product_ids[:count])
    return {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "method": "shuffle sorted gold product IDs; hold out products",
        "train_query_ids": sorted(row["query_id"] for row in train if row["item_id"] not in validation_products),
        "validation_query_ids": sorted(row["query_id"] for row in train if row["item_id"] in validation_products),
    }


def select_queries(rows: list[dict], query_ids: list[str]) -> list[dict]:
    lookup = {row["query_id"]: row for row in rows}
    if len(set(query_ids)) != len(query_ids) or any(qid not in lookup for qid in query_ids):
        raise ValueError("Split contains duplicate or unknown query IDs")
    return [lookup[qid] for qid in query_ids]


def dataset_summary(data: ProjectData) -> dict:
    product_counts = Counter(row["item_id"] for row in data.train)
    return {
        "catalog_products": len(data.catalog),
        "train_queries": len(data.train),
        "test_queries": len(data.test),
        "unique_gold_products": len(product_counts),
        "maximum_queries_per_gold_product": max(product_counts.values()),
        "empty_metadata_fields": {
            field: sum(not str(row.get(field) or "").strip() for row in data.catalog)
            for field in ("title", "store", "features", "description")
        },
        "empty_review_texts": {
            name: sum(not review["text"].strip() for row in rows for review in row["reviews"])
            for name, rows in (("train", data.train), ("test", data.test))
        },
    }
