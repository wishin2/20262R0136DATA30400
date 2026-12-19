"""Synthetic-data tests for supervised retrieval and reused-ranker integration."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_NEURAL = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_NEURAL, "Requires PyTorch/transformers")
class SupervisedRetrievalTests(unittest.TestCase):
    def test_contrastive_loss_masks_duplicate_positives_and_has_gradients(self):
        import torch
        from src.dual_encoder import contrastive_loss
        q = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        d = torch.tensor([[1., 0.], [0., 1.], [1., 0.]], requires_grad=True)
        loss = contrastive_loss(q, d, ["a", "b"], ["a", "b", "a"], 1.)
        expected_forward = .5 * (torch.log1p(torch.exp(torch.tensor(-1.))) + torch.log1p(2 * torch.exp(torch.tensor(-1.))))
        expected_reverse = torch.log1p(torch.exp(torch.tensor(-1.)))
        self.assertAlmostEqual(float(loss.detach()), float(.5 * (expected_forward + expected_reverse)), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_separate_encoder_inputs_have_zero_segments(self):
        from src.dual_encoder import single_inputs
        from src.ranking import TokenStore
        tokens = TokenStore(np.array([[7, 8]]), np.array([[9, 2, 10]]), np.array([2]), np.array([3]),
                            ["p"], ["q"], 1, 2, 0)
        query = single_inputs(tokens, "query", ["q"], "cpu")
        product = single_inputs(tokens, "product", ["p"], "cpu")
        self.assertEqual(query["input_ids"][0, :5].tolist(), [1, 9, 2, 10, 2])
        self.assertEqual(product["input_ids"][0, :4].tolist(), [1, 7, 8, 2])
        self.assertEqual(int(query["token_type_ids"].sum()), 0)

    def test_training_resume_prediction_and_old_ranker_reuse(self):
        import torch
        from transformers import BertConfig, BertModel
        from src.dual_encoder import DualEncoder
        from src.cross_encoder import CrossEncoder
        from src.data import load_project_data, make_split, sha256_file, write_json
        from src.evaluation import write_predictions
        from src.ranking import TokenStore, load_checkpoint, save_checkpoint
        from src.dense import DEFAULT_MODEL, DEFAULT_REVISION
        from supervised_retrieval import parser, run
        import supervised_retrieval
        from rerank_supervised import parser as rank_parser, run as rank_run

        torch.set_num_threads(1)

        def backbone():
            return BertModel(BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=32))

        created = []

        def model_factory():
            model = DualEncoder("synthetic", "local", Path("."), backbone=backbone())
            created.append((model, model.backbone.embeddings.word_embeddings.weight.detach().clone()))
            return model

        class Tokenizer:
            cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

            def __call__(self, texts, **kwargs):
                maximum = kwargs.get("max_length", 64)
                return {"input_ids": [[3 + sum(map(ord, word)) % 48 for word in text.split()][:maximum] for text in texts]}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir, prepared_dir = root / "data", root / "prepared"
            data_dir.mkdir()
            prepared_dir.mkdir()

            def query(qid, item, gold=False):
                row = {"query_id": qid, "reviews": [{"text": f"synthetic object{item} useful"} for _ in range(5)]}
                if gold:
                    row.update(item_id=f"p{item}", category_path="Synthetic")
                return row

            for name, value in {
                "catalog.json": [{"item_id": f"p{i}", "title": f"synthetic object{i} useful"} for i in range(12)],
                "train_gold.json": [query(f"q{i}", i, True) for i in range(10)],
                "test_queries.json": [query("test0", 0), query("test1", 1)],
            }.items():
                write_json(data_dir / name, value)
            (data_dir / "category_taxonomy.txt").write_text("Synthetic\n")
            data = load_project_data(data_dir, False)
            split = {**make_split(data.train, .1, 42), "train_gold_sha256": data.fingerprints["train_gold.json"]}
            write_json(prepared_dir / "split.json", split)
            ids = [row["item_id"] for row in data.catalog]
            for name, qids in (("train", split["train_query_ids"]), ("validation", split["validation_query_ids"]),
                               ("test", [row["query_id"] for row in data.test])):
                write_predictions(prepared_dir / f"{name}_candidates.csv", qids, [ids] * len(qids), set(ids), 12)
            enc = {"model_name": DEFAULT_MODEL, "revision": DEFAULT_REVISION}
            prepared = {"status": "completed", "split": split, "signature": {
                "data_sha256": data.fingerprints, "encoder": enc, "candidate_k": 12, "rerank_k": 10},
                "output_sha256": {path.name: sha256_file(path) for path in prepared_dir.glob("*_candidates.csv")}}
            write_json(prepared_dir / "manifest.json", prepared)
            common = ["--data-dir", str(data_dir), "--ranking-data", str(prepared_dir),
                      "--token-cache", str(root / "tokens"), "--hf-cache", str(root / "hf"),
                      "--query-budget", "24", "--product-budget", "16", "--top-k", "12",
                      "--batch-size", "2", "--encoder-chunk", "2", "--inference-batch-size", "4",
                      "--save-every-steps", "1", "--device", "cpu", "--precision", "fp32", "--allow-small-data"]
            args = parser().parse_args(common + ["--output-dir", str(root / "warmup"), "--warmup-only"])
            run(args, model_factory, Tokenizer)
            self.assertFalse(torch.equal(created[-1][0].backbone.embeddings.word_embeddings.weight, created[-1][1]))
            args = parser().parse_args(common + ["--output-dir", str(root / "reference")])
            reference = run(args, model_factory, Tokenizer)
            self.assertEqual(reference["status"], "completed")
            args.output_dir = root / "resumed"
            real_save = supervised_retrieval.save_checkpoint

            def interrupted(path, payload):
                real_save(path, payload)
                if path.name == "last.pt":
                    raise RuntimeError("synthetic interruption")

            with patch("supervised_retrieval.save_checkpoint", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    run(args, model_factory, Tokenizer)
            args.resume = True
            run(args, model_factory, Tokenizer)
            a = load_checkpoint(root / "reference" / "last.pt")
            b = load_checkpoint(root / "resumed" / "last.pt")
            for key, value in a["model"].items():
                self.assertTrue(torch.equal(value, b["model"][key]), key)
            del a, b
            args.mode, args.resume = "predict", False
            args.output_dir = root / "new_dense"
            args.checkpoint = root / "reference" / "best.pt"
            args.embedding_cache = root / "embedding_cache"
            prediction = run(args, model_factory, Tokenizer)
            self.assertTrue(prediction["trained_on_project_labels"])
            self.assertTrue((args.output_dir / "2022190302_final.csv").exists())
            # External-source fixture for the test-prediction branch: the tiny
            # one-query retrieval task is otherwise perfect and cannot be beaten.
            # This stub is not an experiment result or a performance assertion.
            from src.data import read_json
            stub_source = read_json(args.output_dir / "run.json")
            stub_source["metrics"]["recall@10"] = 0.
            write_json(args.output_dir / "run.json", stub_source)
            # Simulate completed older retrieval sources with the same data/split.
            old_folders = [root / "bm25", root / "old_dense"]
            for folder in old_folders:
                folder.mkdir()
                write_json(folder / "split.json", split)
                for kind, qids in (("validation", split["validation_query_ids"]), ("test", ["test0", "test1"])):
                    write_predictions(folder / f"{kind}_candidates.csv", qids, [ids] * len(qids), set(ids), 12)
                write_json(folder / "run.json", {"status": "completed", "data_sha256": data.fingerprints,
                    "output_sha256": {path.name: sha256_file(path) for path in folder.glob("*_candidates.csv")}})
            token_signature = load_checkpoint(args.checkpoint)["signature"]["token_signature"]
            old_ranker = root / "old_ranker.pt"
            rank_model = CrossEncoder("synthetic", "local", root, backbone=backbone())
            save_checkpoint(old_ranker, {"model": rank_model.state_dict(), "encoder": enc,
                "signature": {"prepared_sha256": sha256_file(prepared_dir / "manifest.json")},
                "token_signature": token_signature})
            rank_args = rank_parser().parse_args(["--data-dir", str(data_dir), "--new-dense-run", str(args.output_dir),
                "--bm25-run", str(old_folders[0]), "--old-dense-run", str(old_folders[1]),
                "--ranking-data", str(prepared_dir), "--checkpoint", str(old_ranker),
                "--token-cache", str(root / "tokens"), "--output-dir", str(root / "reranked"),
                "--candidate-k", "12", "--batch-size", "4", "--min-validation-recall", "-1",
                "--device", "cpu", "--precision", "fp32", "--allow-small-data"])
            rank_factory = lambda: CrossEncoder("synthetic", "local", root, backbone=backbone())
            validated = rank_run(rank_args, rank_factory)
            self.assertEqual(validated["status"], "validated")
            self.assertFalse((rank_args.output_dir / "2022190302_final.csv").exists())
            rank_args.resume, rank_args.predict_test = True, True
            final = rank_run(rank_args, rank_factory)
            self.assertEqual(final["status"], "completed")
            self.assertTrue((rank_args.output_dir / "2022190302_final.csv").exists())
            # A standalone dense result already at 1.0 cannot be improved;
            # automatically skip expensive test reranking in that case.
            stub_source["metrics"]["recall@10"] = 1.
            write_json(args.output_dir / "run.json", stub_source)
            rank_args.output_dir = root / "not_improved"
            rank_args.resume = False
            skipped = rank_run(rank_args, rank_factory)
            self.assertEqual(skipped["status"], "validation_not_improved")
            self.assertFalse((rank_args.output_dir / "2022190302_final.csv").exists())


if __name__ == "__main__":
    unittest.main()
