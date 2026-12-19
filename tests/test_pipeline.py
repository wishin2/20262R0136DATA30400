"""Use synthetic text only; real course data is never embedded in tests."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from run_bm25 import parser, run
from src.bm25 import BM25Index, stable_top_k
from src.data import make_split, select_queries
from src.evaluation import recall_at_k, validate_prediction_file, write_predictions
from src.text import product_text, query_text, tokenize


def query(qid, text, gold=None):
    result = {"query_id": qid, "reviews": [{"text": text} for _ in range(5)]}
    if gold is not None:
        result.update(item_id=gold, category_path="Synthetic > Category")
    return result


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.catalog = [
            {"item_id": "p0", "title": "apple apple banana"},
            {"item_id": "p1", "title": "banana carrot"},
            {"item_id": "p2", "title": ""},
        ]
        self.signature = BM25Index.signature_for("synthetic", 1.2, 0.75, 1)
        self.index = BM25Index.build(self.catalog, self.signature)

    def test_bm25_matches_independent_formula(self):
        lengths = [3, 2, 0]
        average = sum(lengths) / 3
        for term, frequencies in {"apple": [2, 0, 0], "banana": [1, 1, 0], "carrot": [0, 1, 0]}.items():
            df = sum(tf > 0 for tf in frequencies)
            idf = math.log(1 + (3 - df + 0.5) / (df + 0.5))
            expected = [idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / average))
                        if tf else 0 for tf, dl in zip(frequencies, lengths)]
            actual = self.index.weights[self.index.vocabulary[term]].toarray().ravel()
            np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_search_exact_ties_unknown_tokens_and_batch_invariance(self):
        queries = [query("q0", "apple"), query("q1", "carrot"), query("q2", "unknownword")]
        first, diagnostic = self.index.search(queries, 3, 1)
        second, _ = self.index.search(queries, 3, 3)
        self.assertEqual(first, second)
        self.assertEqual(first[0][0], "p0")
        self.assertEqual(first[1][0], "p1")
        self.assertEqual(first[2], ["p0", "p1", "p2"])
        self.assertEqual(diagnostic["queries_without_vocabulary_overlap"], 1)

    def test_cutoff_ties_use_catalog_order(self):
        np.testing.assert_array_equal(stable_top_k(np.array([1., 3., 1., 1.]), 3), [1, 0, 2])
        np.testing.assert_array_equal(stable_top_k(np.zeros(20), 10), np.arange(10))

    def test_query_frequency_modes_have_expected_effect(self):
        # A repeated apple can outweigh the carrot document only in count mode.
        catalog = [{"item_id": "a", "title": "apple"}, {"item_id": "b", "title": "carrot carrot"}]
        index = BM25Index.build(catalog, self.signature)
        queries = [query("q", "apple apple apple carrot")]
        binary, _ = index.search(queries, 2, query_term_frequency="binary")
        counted, _ = index.search(queries, 2, query_term_frequency="count")
        self.assertEqual(binary[0][0], "b")
        self.assertEqual(counted[0][0], "a")

    def test_cache_roundtrip_and_parameter_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.index.save(path)
            loaded = BM25Index.load(path, self.signature)
            self.assertEqual(loaded.search([query("q", "apple")], 3)[0],
                             self.index.search([query("q", "apple")], 3)[0])
            with self.assertRaises(ValueError):
                BM25Index.load(path, {**self.signature, "b": 0.5})
            with (path / "weights.npz").open("ab") as stream:
                stream.write(b"corrupted")
            with self.assertRaises(ValueError):
                BM25Index.load(path, self.signature)

    def test_empty_catalog_text_is_supported(self):
        index = BM25Index.build([{"item_id": "a"}, {"item_id": "b"}], self.signature)
        self.assertEqual(index.search([query("q", "anything")], 2)[0], [["a", "b"]])


class DataAndEvaluationTests(unittest.TestCase):
    def test_product_disjoint_repeatable_split(self):
        rows = [query(f"q{i}", "synthetic", f"p{i // 2}") for i in range(20)]
        split = make_split(rows, 0.2, 42)
        self.assertEqual(split, make_split(list(reversed(rows)), 0.2, 42))
        train = select_queries(rows, split["train_query_ids"])
        valid = select_queries(rows, split["validation_query_ids"])
        self.assertFalse({r["item_id"] for r in train} & {r["item_id"] for r in valid})
        self.assertEqual(len(train) + len(valid), len(rows))

    def test_text_uses_all_reviews_and_only_product_metadata(self):
        row = query("secret_id", "")
        row["reviews"] = [{"text": f"word{i}", "rating": 999} for i in range(5)]
        self.assertEqual(tokenize(query_text(row)), [f"word{i}" for i in range(5)])
        product = {"item_id": "secret_id", "title": "A &amp; B", "features": ["<b>C</b>"], "store": None}
        self.assertEqual(tokenize(product_text(product)), ["a", "b", "c"])

    def test_single_gold_metric_and_missing_predictions(self):
        gold = {"q0": "p0", "q1": "p1"}
        ranked = {"q0": ["p0", "p2"], "q1": ["p2", "p1"]}
        self.assertEqual(recall_at_k(gold, ranked, (1, 2)), {"recall@1": .5, "recall@2": 1.})
        with self.assertRaises(ValueError):
            recall_at_k(gold, {"q0": ["p0"]}, (1,))
        with self.assertRaises(ValueError):
            recall_at_k(gold, {"q0": ["p0", "p0"], "q1": ["p1", "p2"]}, (1,))

    def test_submission_validation_rejects_bad_rankings_and_wrong_order(self):
        ids = {f"p{i}" for i in range(12)}
        ranking = [f"p{i}" for i in range(10)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "submission.csv"
            write_predictions(path, ["q0", "q1"], [ranking, list(reversed(ranking))], ids, 10)
            self.assertTrue(validate_prediction_file(path, ["q0", "q1"], ids)["valid"])
            with self.assertRaises(ValueError):
                validate_prediction_file(path, ["q1", "q0"], ids)
            for bad in [ranking[:-1], ["p0"] * 10, ["unknown"] + ranking[1:]]:
                with self.assertRaises(ValueError):
                    write_predictions(path, ["q0"], [bad], ids, 10)
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow(["q2", "p0"])
            with self.assertRaises(ValueError):
                validate_prediction_file(path, ["q0", "q1"], ids)

    def test_full_cli_pipeline_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir, output = root / "data", root / "run"
            data_dir.mkdir()
            for name, rows in {
                "catalog.json": [{"item_id": f"p{i}", "title": f"unique{i} product"} for i in range(12)],
                "train_gold.json": [query(f"train{i}", f"unique{i}", f"p{i}") for i in range(10)],
                "test_queries.json": [query(f"test{i}", f"unique{i}") for i in range(2)],
            }.items():
                (data_dir / name).write_text(json.dumps(rows), encoding="utf-8")
            (data_dir / "category_taxonomy.txt").write_text("Synthetic > Category\n", encoding="utf-8")
            args = parser().parse_args(["--data-dir", str(data_dir), "--output-dir", str(output),
                                       "--student-id", "TEST", "--top-k", "10", "--allow-small-data"])
            manifest = run(args)
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["metrics"]["recall@10"], 1.)
            result = validate_prediction_file(output / "TEST_final.csv", ["test0", "test1"],
                                              {f"p{i}" for i in range(12)})
            self.assertEqual(result["rows"], 2)
            self.assertFalse(manifest["official_data_counts_required"])
            self.assertIsNone(manifest["kaggle_recall_at_10"])
            # Finished experiments must not silently overwrite their own artifacts.
            with self.assertRaises(ValueError):
                run(args)


if __name__ == "__main__":
    unittest.main()
