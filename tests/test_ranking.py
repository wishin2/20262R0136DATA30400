"""Offline synthetic-data tests, including real backbone updates and resume."""
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data import write_json
from src.ranking import TokenStore, fuse_candidates, sample_group

HAS_NEURAL = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


class FusionAndSamplingTests(unittest.TestCase):
    def test_rrf_union_and_stable_ties(self):
        items = [f"p{i}" for i in range(12)]
        first = items[:10]
        second = items[2:12]
        result = fuse_candidates([first], [second], items, 10)[0]
        expected = sorted(items, key=lambda item: (
            -(sum(.5 / (60 + ranking.index(item) + 1) for ranking in (first, second) if item in ranking)),
            items.index(item)))[:10]
        self.assertEqual(result, expected)
        self.assertEqual(len(set(result)), 10)

    def test_gold_never_used_as_a_negative_and_target_is_shuffled(self):
        items = [f"p{i}" for i in range(20)]
        targets = []
        for seed in range(20):
            group, target = sample_group("p0", items[:10], items, seed)
            self.assertEqual(group[target], "p0")
            self.assertEqual(len(group), 5)
            self.assertEqual(len(set(group)), 5)
            targets.append(target)
        self.assertGreater(len(set(targets)), 1)
        self.assertEqual(sample_group("p0", items[:10], items, 42), sample_group("p0", items[:10], items, 42))


class StubTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=32, **kwargs):
        return {"input_ids": [[3 + sum(map(ord, token)) % 48 for token in text.split()][:max_length] for text in texts]}


class TokenBudgetTests(unittest.TestCase):
    def test_five_reviews_and_both_pair_segments_survive(self):
        catalog = [{"item_id": "p", "title": "product token"}]
        query = {"query_id": "q", "reviews": [{"text": f"review{i} " * 20} for i in range(5)]}
        store = TokenStore.build(catalog, [query], StubTokenizer(), 24, 8)
        ids = store.queries[0, :store.query_lengths[0]].tolist()
        self.assertEqual(ids.count(2), 4)
        self.assertEqual(store.query_lengths[0], 24)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            store.save(folder, {"version": 1})
            again = TokenStore.load(folder, {"version": 1})
            np.testing.assert_array_equal(store.queries, again.queries)
            with self.assertRaises(ValueError):
                TokenStore.load(folder, {"version": 2})


@unittest.skipUnless(HAS_NEURAL, "Requires dense/PyTorch dependencies")
class RankingPipelineTests(unittest.TestCase):
    def test_full_pipeline_backbone_updates_training_resume_and_prediction_resume(self):
        import torch
        from transformers import BertConfig, BertModel
        from src.cross_encoder import CrossEncoder
        from src.ranking import load_checkpoint
        from run_bm25 import parser as bm25_parser, run as bm25_run
        from run_dense import parser as dense_parser, run as dense_run
        from prepare_ranking import parser as prep_parser, prepare
        from train_ranker import parser as train_parser, train
        from predict_ranker import parser as pred_parser, predict
        import train_ranker
        import predict_ranker

        torch.set_num_threads(1)
        created = []

        def model_factory():
            backbone = BertModel(BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1,
                                            num_attention_heads=2, intermediate_size=32))
            model = CrossEncoder("synthetic", "local", Path("."), dropout=.1, backbone=backbone)
            created.append((model, {key: value.detach().clone() for key, value in model.backbone.state_dict().items()}))
            return model

        class Encoder:
            def encode_products(self, rows, max_length):
                indices = [int(re.search(r"object(\d+)", row["title"]).group(1)) for row in rows]
                return np.eye(12, dtype=np.float32)[indices], {"texts": len(rows)}

            def encode_queries(self, rows, max_length):
                indices = [int(re.search(r"object(\d+)", row["reviews"][0]["text"]).group(1)) for row in rows]
                return np.eye(12, dtype=np.float32)[indices], {"texts": len(rows) * 5}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()

            def query(qid, index, gold=False):
                row = {"query_id": qid, "reviews": [{"text": f"object{index} useful"} for _ in range(5)]}
                if gold:
                    row.update(item_id=f"p{index}", category_path="Synthetic")
                return row

            for filename, rows in {
                "catalog.json": [{"item_id": f"p{i}", "title": f"object{i} useful"} for i in range(12)],
                "train_gold.json": [query(f"train{i}", i, True) for i in range(10)],
                "test_queries.json": [query("test0", 0), query("test1", 1)],
            }.items():
                write_json(data / filename, rows)
            (data / "category_taxonomy.txt").write_text("Synthetic\n")
            bm25, dense, cache, index = root / "bm25", root / "dense", root / "cache", root / "index"
            bm25_run(bm25_parser().parse_args(["--data-dir", str(data), "--output-dir", str(bm25),
                                             "--index-dir", str(index), "--allow-small-data", "--top-k", "12", "--student-id", "TEST"]))
            dense_run(dense_parser().parse_args(["--data-dir", str(data), "--output-dir", str(dense),
                                                "--cache-dir", str(cache), "--hf-cache", str(root / "hf"),
                                                "--split-file", str(bm25 / "split.json"), "--allow-small-data",
                                                "--top-k", "12", "--student-id", "TEST", "--device", "cpu", "--precision", "fp32"]),
                      encoder_factory=lambda *args: Encoder())
            ranking = root / "ranking"
            prepared = prepare(prep_parser().parse_args(["--data-dir", str(data), "--output-dir", str(ranking),
                                                         "--bm25-run", str(bm25), "--dense-run", str(dense),
                                                         "--bm25-index", str(index), "--dense-cache", str(cache),
                                                         "--candidate-k", "12", "--rerank-k", "12", "--device", "cpu",
                                                         "--allow-small-data", "--student-id", "TEST"]),
                               encoder_factory=lambda *args: Encoder())
            self.assertEqual(prepared["training_queries"], 9)
            self.assertEqual(prepared["validation_queries"], 1)
            # Training candidate construction must preserve the held-out boundary.
            self.assertFalse(set(prepared["split"]["train_query_ids"]) & set(prepared["split"]["validation_query_ids"]))
            common = ["--data-dir", str(data), "--ranking-data", str(ranking), "--token-cache", str(root / "tokens"),
                      "--hf-cache", str(root / "hf"), "--epochs", "2", "--batch-size", "2", "--gradient-accumulation", "2",
                      "--inference-batch-size", "8", "--hard-negatives", "2", "--random-negatives", "1", "--hard-pool", "10",
                      "--query-budget", "24", "--product-budget", "16", "--save-every-steps", "1", "--learning-rate", ".001",
                      "--device", "cpu", "--precision", "fp32", "--allow-small-data"]
            warm_args = train_parser().parse_args(common + ["--output-dir", str(root / "warmup"), "--warmup-only"])
            warm = train(warm_args, model_factory, StubTokenizer)
            self.assertTrue(warm["warmup_only"])
            self.assertTrue(any(not torch.equal(value, created[-1][1][key]) for key, value in created[-1][0].backbone.state_dict().items()))
            reference = root / "reference"
            args = train_parser().parse_args(common + ["--output-dir", str(reference)])
            complete = train(args, model_factory, StubTokenizer)
            self.assertEqual(complete["status"], "completed")
            self.assertEqual(len(complete["history"]), 2)
            interrupted = root / "interrupted"
            args.output_dir = interrupted
            real_save = train_ranker.save_checkpoint
            calls = []

            def stop_after_saved(path, payload):
                real_save(path, payload)
                calls.append(path)
                if path.name == "last.pt":
                    raise RuntimeError("simulated interruption after valid checkpoint")

            with patch("train_ranker.save_checkpoint", side_effect=stop_after_saved):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    train(args, model_factory, StubTokenizer)
            self.assertTrue(calls)
            args.resume = True
            resumed = train(args, model_factory, StubTokenizer)
            self.assertEqual(resumed["status"], "completed")
            ref_state, resumed_state = load_checkpoint(reference / "last.pt"), load_checkpoint(interrupted / "last.pt")
            self.assertEqual(ref_state["global_step"], resumed_state["global_step"])
            for key, value in ref_state["model"].items():
                self.assertTrue(torch.equal(value, resumed_state["model"][key]), key)
            pred_args = pred_parser().parse_args(["--data-dir", str(data), "--ranking-data", str(ranking),
                                                 "--checkpoint", str(reference / "best.pt"), "--token-cache", str(root / "tokens"),
                                                 "--output-dir", str(root / "prediction"), "--device", "cpu", "--precision", "fp32",
                                                 "--batch-size", "8", "--student-id", "TEST", "--allow-small-data"])
            real_write = predict_ranker.write_predictions

            def stop_before_csv(path, *a):
                if path.name == "test_candidates.csv":
                    raise RuntimeError("simulated interruption after prediction part")
                return real_write(path, *a)

            with patch("predict_ranker.write_predictions", side_effect=stop_before_csv):
                with self.assertRaisesRegex(RuntimeError, "prediction part"):
                    predict(pred_args, model_factory)
            pred_args.resume = True
            with patch("predict_ranker.rerank", side_effect=AssertionError("Completed parts must be reused")):
                result = predict(pred_args, model_factory)
            self.assertEqual(result["status"], "completed")
            self.assertTrue((root / "prediction" / "TEST_final.csv").is_file())
            self.assertIsNone(result["kaggle_recall_at_10"])


if __name__ == "__main__":
    unittest.main()
