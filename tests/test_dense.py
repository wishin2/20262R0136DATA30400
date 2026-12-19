"""Offline dense tests: synthetic text and a tiny randomly initialized BERT."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data import make_split, sha256_file, write_json
from src.dense import (TextEncoder, cached_embeddings, combine_review_vectors,
                       masked_mean_pool, normalize_vectors, search_dense, verified_split)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class DenseArrayTests(unittest.TestCase):
    def test_normalization_and_review_mean_ignore_empty_reviews(self):
        normalized = normalize_vectors(np.array([[3., 4.], [0., 0.]]))
        np.testing.assert_allclose(normalized, [[.6, .8], [0., 0.]], atol=1e-7)
        vectors = np.array([[[2., 0.], [0., 3.], [999., 0.], [0., 0.], [0., 0.]]])
        combined = combine_review_vectors(vectors, np.array([[1, 1, 0, 0, 0]], dtype=bool))
        np.testing.assert_allclose(combined, [[2 ** -.5, 2 ** -.5]], atol=1e-6)
        np.testing.assert_array_equal(combine_review_vectors(vectors, np.zeros((1, 5), dtype=bool)), [[0., 0.]])

    def test_sharded_cache_reuse_integrity_and_signature(self):
        records = [{"item_id": str(i)} for i in range(5)]
        calls = []

        def encode(rows):
            calls.append(len(rows))
            return normalize_vectors(np.array([[int(row["item_id"]) + 1., 1.] for row in rows])), {"texts": len(rows)}

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            vectors, diagnostic = cached_embeddings(records, "item_id", folder, {"version": 1}, encode, 2)
            self.assertEqual(calls, [2, 2, 1])
            self.assertEqual(diagnostic["reused_rows"], 0)
            again, diagnostic = cached_embeddings(records, "item_id", folder, {"version": 1}, encode, 2)
            np.testing.assert_array_equal(vectors, again)
            self.assertEqual(calls, [2, 2, 1])
            self.assertEqual(diagnostic["reused_rows"], 5)
            with self.assertRaises(ValueError):
                cached_embeddings(records, "item_id", folder, {"version": 2}, encode, 2)
            with self.assertRaises(ValueError):
                cached_embeddings(list(reversed(records)), "item_id", folder, {"version": 1}, encode, 2)
            with (folder / "00000000.npy").open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaises(ValueError):
                cached_embeddings(records, "item_id", folder, {"version": 1}, encode, 2)

    def test_partial_cache_resumes_completed_shards(self):
        records = [{"item_id": str(i)} for i in range(4)]
        first_calls = []

        def interrupted(rows):
            first_calls.append(rows[0]["item_id"])
            if len(first_calls) > 1:
                raise RuntimeError("simulated interruption")
            return np.ones((len(rows), 2), dtype=np.float32), {}

        resumed_calls = []

        def resume(rows):
            resumed_calls.append(rows[0]["item_id"])
            return np.ones((len(rows), 2), dtype=np.float32), {}

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with self.assertRaises(RuntimeError):
                cached_embeddings(records, "item_id", folder, {}, interrupted, 2)
            _, diagnostic = cached_embeddings(records, "item_id", folder, {}, resume, 2)
            self.assertEqual(resumed_calls, ["2"])
            self.assertEqual(diagnostic["reused_rows"], 2)

    def test_verified_split_rejects_changed_data_and_product_leakage(self):
        rows = [{"query_id": f"q{i}", "item_id": f"p{i // 2}"} for i in range(12)]
        split = {**make_split(rows, .25, 42), "train_gold_sha256": "expected"}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "split.json"
            write_json(path, split)
            self.assertEqual(verified_split(rows, "expected", path, 42, .25), split)
            with self.assertRaises(ValueError):
                verified_split(rows, "changed", path, 42, .25)
            valid_id = split["validation_query_ids"][0]
            changed_rows = [dict(row) for row in rows]
            by_id = {row["query_id"]: row for row in changed_rows}
            by_id[split["train_query_ids"][0]]["item_id"] = by_id[valid_id]["item_id"]
            with self.assertRaises(ValueError):
                verified_split(changed_rows, "expected", path, 42, .25)


@unittest.skipUnless(HAS_TORCH, "PyTorch is needed for tensor/search tests")
class DenseTensorTests(unittest.TestCase):
    def test_pooling_excludes_padding(self):
        import torch
        hidden = torch.tensor([[[1., 2.], [3., 4.], [900., 900.]]])
        mask = torch.tensor([[1, 1, 0]])
        np.testing.assert_array_equal(masked_mean_pool(hidden, mask).numpy(), [[2., 3.]])

    def test_exact_search_matches_brute_force_and_ties(self):
        products = normalize_vectors(np.array([[1., 0.], [0., 1.], [1., 0.], [-1., 0.]]))
        queries = normalize_vectors(np.array([[1., 0.], [0., 1.], [0., 0.]]))
        ids = ["a", "b", "c", "d"]
        actual = search_dense(queries, products, ids, 3, 1, "cpu")
        expected = []
        for scores in queries @ products.T:
            positions = sorted(range(len(ids)), key=lambda i: (-scores[i], i))[:3]
            expected.append([ids[i] for i in positions])
        self.assertEqual(actual, expected)
        self.assertEqual(actual, search_dense(queries, products, ids, 3, 3, "cpu"))


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "Transformer integration needs dense dependencies")
class TinyEncoderTests(unittest.TestCase):
    def test_real_transformer_forward_and_pipeline_offline(self):
        import torch
        from transformers import BertConfig, BertModel
        from run_dense import parser, run

        class Tokenizer:
            def __call__(self, texts, padding, truncation, max_length, return_tensors):
                values = [[1] + [3 + sum(map(ord, word)) % 24 for word in text.split()] + [2] for text in texts]
                values = [value[:max_length] for value in values]
                width = max(map(len, values))
                return {"input_ids": torch.tensor([value + [0] * (width - len(value)) for value in values]),
                        "attention_mask": torch.tensor([[1] * len(value) + [0] * (width - len(value)) for value in values])}

        tiny = BertModel(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                                    num_attention_heads=2, intermediate_size=32))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()), patch(
                    "transformers.AutoModel.from_pretrained", return_value=tiny):
                encoder = TextEncoder("synthetic", "local", "cpu", "fp32", root / "hf", 4)
            empty_query = {"query_id": "empty", "reviews": [{"text": ""} for _ in range(5)]}
            empty_vectors, _ = encoder.encode_queries([empty_query], 16)
            np.testing.assert_array_equal(empty_vectors, np.zeros((1, 16)))
            data_dir = root / "data"
            data_dir.mkdir()

            def query(qid, index, gold=False):
                row = {"query_id": qid, "reviews": [{"text": f"object{index} useful"} for _ in range(5)]}
                if gold:
                    row.update(item_id=f"p{index}", category_path="Synthetic")
                return row

            train = [query(f"train{i}", i, True) for i in range(10)]
            for name, value in {
                "catalog.json": [{"item_id": f"p{i}", "title": f"object{i} useful"} for i in range(12)],
                "train_gold.json": train,
                "test_queries.json": [query("test0", 0), query("test1", 1)],
            }.items():
                (data_dir / name).write_text(json.dumps(value), encoding="utf-8")
            (data_dir / "category_taxonomy.txt").write_text("Synthetic\n", encoding="utf-8")
            split_path = root / "bm25_split.json"
            write_json(split_path, {**make_split(train, .1, 42),
                                    "train_gold_sha256": sha256_file(data_dir / "train_gold.json")})
            common = ["--data-dir", str(data_dir), "--split-file", str(split_path),
                      "--cache-dir", str(root / "cache"), "--hf-cache", str(root / "hf"),
                      "--allow-small-data", "--device", "cpu", "--precision", "fp32", "--top-k", "10",
                      "--student-id", "TEST", "--shard-size", "4", "--batch-size", "4"]
            args = parser().parse_args(common + ["--output-dir", str(root / "warmup"), "--warmup-only"])
            manifest = run(args, encoder_factory=lambda *a: encoder)
            self.assertTrue(manifest["warmup_only"])
            self.assertFalse((root / "warmup" / "TEST_final.csv").exists())
            args = parser().parse_args(common + ["--output-dir", str(root / "full")])
            manifest = run(args, encoder_factory=lambda *a: encoder)
            self.assertEqual(manifest["status"], "completed")
            self.assertIsNone(manifest["kaggle_recall_at_10"])
            self.assertTrue((root / "full" / "TEST_final.csv").exists())

            def no_encoder(*a):
                raise AssertionError("Complete caches must not load/download any encoder")

            args.output_dir = root / "cached"
            cached_manifest = run(args, encoder_factory=no_encoder)
            self.assertEqual(manifest["metrics"], cached_manifest["metrics"])
            self.assertEqual((root / "full" / "TEST_final.csv").read_bytes(),
                             (root / "cached" / "TEST_final.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
