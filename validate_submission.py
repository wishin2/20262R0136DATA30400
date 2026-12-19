"""Validate a prediction CSV locally. Never display review text."""
import argparse
from pathlib import Path

from src.data import read_json, validate_queries, validate_records
from src.evaluation import validate_prediction_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args()
    catalog = read_json(args.data_dir / "catalog.json")
    queries = read_json(args.data_dir / "test_queries.json")
    validate_records(catalog, "item_id", "catalog")
    validate_queries(queries, "test")
    result = validate_prediction_file(args.submission, [row["query_id"] for row in queries],
                                      {row["item_id"] for row in catalog})
    print(f"Valid: {result['rows']} rows, 10 distinct catalog products per query, matching query order")


if __name__ == "__main__":
    main()
