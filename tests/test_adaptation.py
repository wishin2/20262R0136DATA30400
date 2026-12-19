"""Synthetic-only tests for warm-start ranker adaptation and prediction gating."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_NEURAL = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(HAS_NEURAL, "Requires PyTorch/transformers")
class AdaptationTests(unittest.TestCase):
    def fixture(self, root):
        import torch
        from transformers import BertConfig, BertModel
        from src.data import load_project_data, make_split, sha256_file, write_json
        from src.dense import DEFAULT_MODEL, DEFAULT_REVISION, cached_embeddings
        from src.ranking import TokenStore, save_checkpoint
        from src.dual_encoder import DualEncoder, encode_records
        from src.cross_encoder import CrossEncoder
        from src.evaluation import write_predictions
        from src.bm25 import BM25Index
        from src.data import select_queries
        import hashlib
        import json

        torch.set_num_threads(1)
        torch.manual_seed(11)

        def backbone():
            return BertModel(BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=32))

        class Tokenizer:
            cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[3 + sum(map(ord, word)) % 48 for word in text.split()][:kwargs.get("max_length", 64)] for text in texts]}

        data_dir = root / "data"
        data_dir.mkdir()

        def query(qid, index, gold=False):
            row = {"query_id": qid, "reviews": [{"text": f"synthetic object{index} useful"} for _ in range(5)]}
            if gold:
                row.update(item_id=f"p{index}", category_path="Synthetic")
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
        parent = root / "parent"
        parent.mkdir()
        write_json(parent / "split.json", split)
        ids = [row["item_id"] for row in data.catalog]
        for kind, qids in (("train", split["train_query_ids"]), ("validation", split["validation_query_ids"]), ("test", ["test0", "test1"])):
            write_predictions(parent / f"{kind}_candidates.csv", qids, [ids] * len(qids), set(ids), 12)
        enc = {"model_name": DEFAULT_MODEL, "revision": DEFAULT_REVISION}
        manifest = {"status": "completed", "split": split, "signature": {
            "data_sha256": data.fingerprints, "encoder": enc, "candidate_k": 12, "rerank_k": 10},
            "output_sha256": {p.name: sha256_file(p) for p in parent.glob("*_candidates.csv")}}
        write_json(parent / "manifest.json", manifest)
        token_signature = {"ranking_version": 1, "data_sha256": data.fingerprints,
            "model_name": DEFAULT_MODEL, "revision": DEFAULT_REVISION, "query_budget": 24, "product_budget": 16,
            "review_allocation": "equal budgets across five reviews; four SEP delimiters"}
        tokens = TokenStore.build(data.catalog, data.train + data.test, Tokenizer(), 24, 16)
        tokens.save(root / "tokens", token_signature)
        retriever = DualEncoder(DEFAULT_MODEL, DEFAULT_REVISION, root, backbone=backbone())
        retriever_checkpoint = root / "retriever.pt"
        save_checkpoint(retriever_checkpoint, {"model": retriever.state_dict()})
        new_signature = {"checkpoint_sha256": sha256_file(retriever_checkpoint), "token_signature": token_signature,
                         "precision": "fp32", "top_k": 12}
        cache_signature = {**new_signature, "data_sha256": data.fingerprints}
        cached_embeddings(data.catalog, "item_id", root / "embeddings" / "catalog", {**cache_signature, "kind": "catalog"},
            lambda rows: (encode_records(retriever, tokens, "product", rows, "item_id", "cpu", "fp32", 4), {}), 512)
        folders = [root / "bm25", root / "dense_old", root / "dense_new"]
        for index, folder in enumerate(folders):
            folder.mkdir()
            write_json(folder / "split.json", split)
            for kind, qids in (("validation", split["validation_query_ids"]), ("test", ["test0", "test1"])):
                write_predictions(folder / f"{kind}_candidates.csv", qids, [ids] * len(qids), set(ids), 12)
            source = {"status": "completed", "data_sha256": data.fingerprints, "metrics": {"recall@10": .551},
                      "output_sha256": {p.name: sha256_file(p) for p in folder.glob("*_candidates.csv")}}
            if index == 2:
                source.update(signature=new_signature, trained_on_project_labels=True)
            elif index == 1:
                source["encoder"] = enc
            else:
                source["config"] = {"k1": 1.2, "b": .75, "title_repeat": 1, "query_term_frequency": "binary"}
            write_json(folder / "run.json", source)
        old_cache = root / "old_embeddings"
        cached_embeddings(data.catalog, "item_id", old_cache / "catalog",
            {**enc, "kind": "catalog", "source_sha256": data.fingerprints["catalog.json"]},
            lambda block: (encode_records(retriever, tokens, "product", block, "item_id", "cpu", "fp32", 4), {}), 256)
        train_ids_hash = hashlib.sha256(json.dumps(split["train_query_ids"]).encode()).hexdigest()
        cached_embeddings(select_queries(data.train, split["train_query_ids"]), "query_id", old_cache / "ranking_train",
            {**enc, "kind": "ranking_train", "source_sha256": data.fingerprints["train_gold.json"], "training_ids_sha256": train_ids_hash},
            lambda block: (encode_records(retriever, tokens, "query", block, "query_id", "cpu", "fp32", 4), {}), 256)
        bm25_signature = BM25Index.signature_for(data.fingerprints["catalog.json"], 1.2, .75, 1)
        BM25Index.build(data.catalog, bm25_signature).save(root / "bm25_index")
        pool = root / "pool"
        pool.mkdir()
        write_json(pool / "run.json", {"validation_complete": True, "status": "validation_not_improved",
            "selected_candidate_weights": [.25, .25, .5], "signature": {"candidate_k": 12,
            "sources": [sha256_file(folder / "run.json") for folder in folders]}})
        old_ranker = CrossEncoder(DEFAULT_MODEL, DEFAULT_REVISION, root, backbone=backbone())
        old_checkpoint = root / "old_ranker.pt"
        save_checkpoint(old_checkpoint, {"model": old_ranker.state_dict(), "encoder": enc, "token_signature": token_signature,
            "signature": {"prepared_sha256": sha256_file(parent / "manifest.json")}})
        return dict(data=data_dir, parent=parent, folders=folders, pool=pool, old_checkpoint=old_checkpoint,
                    retriever_checkpoint=retriever_checkpoint, tokens=root / "tokens", embeddings=root / "embeddings",
                    old_embeddings=old_cache, bm25_index=root / "bm25_index",
                    backbone=backbone, old_model=old_ranker, tokenizer=Tokenizer)

    def test_preparation_warm_start_and_resume(self):
        import torch
        from src.data import read_json, sha256_file
        from src.cross_encoder import CrossEncoder
        from src.dual_encoder import DualEncoder
        from src.ranking import load_checkpoint
        from prepare_ranker_adaptation import parser as prep_parser, prepare
        from run_ranker_adaptation import parser, run
        import train_ranker

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            f = self.fixture(root)
            old_hash = sha256_file(f["old_checkpoint"])
            prepared_dir = root / "adapted_data"
            prep_args = prep_parser().parse_args(["--data-dir", str(f["data"]), "--ranking-data", str(f["parent"]),
                "--new-dense-run", str(f["folders"][2]), "--bm25-run", str(f["folders"][0]), "--old-dense-run", str(f["folders"][1]),
                "--validated-pool", str(f["pool"]), "--retriever-checkpoint", str(f["retriever_checkpoint"]),
                "--token-cache", str(f["tokens"]), "--embedding-cache", str(f["embeddings"]),
                "--old-dense-cache", str(f["old_embeddings"]), "--bm25-index", str(f["bm25_index"]),
                "--output-dir", str(prepared_dir), "--device", "cpu", "--batch-size", "4", "--allow-small-data"])
            prepared = prepare(prep_args, lambda: DualEncoder("synthetic", "local", root, backbone=f["backbone"]()), f["tokenizer"])
            self.assertEqual(prepared["status"], "completed")
            self.assertFalse(set(prepared["split"]["train_query_ids"]) & set(prepared["split"]["validation_query_ids"]))
            common = ["--data-dir", str(f["data"]), "--ranking-data", str(prepared_dir),
                "--parent-checkpoint", str(f["old_checkpoint"]), "--token-cache", str(f["tokens"]),
                "--new-dense-run", str(f["folders"][2]), "--fusion-run", str(root / "missing_fusion"),
                "--hf-cache", str(root / "hf"), "--query-budget", "24", "--product-budget", "16",
                "--batch-size", "2", "--gradient-accumulation", "2", "--inference-batch-size", "4",
                "--device", "cpu", "--precision", "fp32", "--allow-small-data"]
            created = []

            def factory():
                model = CrossEncoder("synthetic", "local", root, backbone=f["backbone"]())
                created.append(model)
                return model

            def train_function(options):
                return train_ranker.train(options, factory, f["tokenizer"])

            warm_args = parser().parse_args(common + ["--mode", "warmup", "--warmup-dir", str(root / "warmup")])
            real_batch = train_ranker.make_training_batch
            checked = []

            def check_initial(*a, **kw):
                for key, value in created[-1].state_dict().items():
                    self.assertTrue(torch.equal(value, f["old_model"].state_dict()[key]), key)
                checked.append(True)
                return real_batch(*a, **kw)

            with patch("train_ranker.make_training_batch", side_effect=check_initial):
                warm = run(warm_args, train_function=train_function)
            self.assertTrue(warm["warmup_only"])
            self.assertTrue(checked)
            self.assertTrue(any(not torch.equal(value, f["old_model"].state_dict()[key]) for key, value in created[-1].state_dict().items()))
            args = parser().parse_args(common + ["--mode", "train", "--training-dir", str(root / "reference")])
            trained = run(args, train_function=train_function)
            self.assertEqual(trained["status"], "completed")
            self.assertEqual(len(trained["history"]), 1)
            self.assertEqual(trained["signature"]["init_checkpoint_sha256"], old_hash)
            self.assertEqual(sha256_file(f["old_checkpoint"]), old_hash)
            args.training_dir = root / "interrupted"
            real_save = train_ranker.save_checkpoint

            def interrupt(path, payload):
                real_save(path, payload)
                if path.name == "last.pt":
                    raise RuntimeError("synthetic interruption")

            with patch("train_ranker.save_checkpoint", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    run(args, train_function=train_function)
            args.resume = True
            resumed = run(args, train_function=train_function)
            self.assertEqual(resumed["status"], "completed")
            original = load_checkpoint(root / "reference" / "last.pt")
            continued = load_checkpoint(root / "interrupted" / "last.pt")
            for key, value in original["model"].items():
                self.assertTrue(torch.equal(value, continued["model"][key]), key)

    def test_prediction_gate_checks_best_baseline_and_forwards_paths(self):
        from src.data import write_json, sha256_file
        from run_ranker_adaptation import parser, run
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, training, dense = root / "prepared", root / "training", root / "dense"
            prepared.mkdir()
            training.mkdir()
            dense.mkdir()
            write_json(prepared / "manifest.json", {"status": "completed", "signature": {"data_sha256": {"sample": "hash"}}})
            record = {"status": "completed", "best_recall_at_10": .54,
                      "signature": {"prepared_sha256": sha256_file(prepared / "manifest.json")}}
            write_json(training / "run.json", record)
            write_json(dense / "run.json", {"status": "completed", "data_sha256": {"sample": "hash"}, "metrics": {"recall@10": .551}})
            args = parser().parse_args(["--mode", "predict", "--data-dir", str(root / "data"), "--ranking-data", str(prepared),
                "--training-dir", str(training), "--new-dense-run", str(dense), "--fusion-run", str(root / "none"),
                "--output-dir", str(root / "predictions")])
            calls = []
            # Below the saved baseline: still predicts, so the pipeline always yields test rankings.
            run(args, predict_function=lambda options: calls.append(options))
            self.assertEqual(len(calls), 1)
            record["best_recall_at_10"] = .60
            write_json(training / "run.json", record)
            run(args, predict_function=lambda options: calls.append(options))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0].checkpoint, training / "best.pt")
            self.assertEqual(calls[0].ranking_data, prepared)

    def test_warm_start_rejects_wrong_parent_provenance(self):
        import shutil
        from src.data import read_json, write_json
        from src.cross_encoder import CrossEncoder
        from run_ranker_adaptation import parser, run
        import train_ranker
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            f = self.fixture(root)
            bad = root / "bad_preparation"
            shutil.copytree(f["parent"], bad)
            manifest = read_json(bad / "manifest.json")
            manifest["parent_preparation_sha256"] = "wrong-parent-fingerprint"
            write_json(bad / "manifest.json", manifest)
            args = parser().parse_args(["--mode", "warmup", "--data-dir", str(f["data"]), "--ranking-data", str(bad),
                "--parent-checkpoint", str(f["old_checkpoint"]), "--token-cache", str(f["tokens"]),
                "--warmup-dir", str(root / "bad_warmup"), "--query-budget", "24", "--product-budget", "16",
                "--device", "cpu", "--precision", "fp32", "--allow-small-data"])
            def training(options):
                factory = lambda: CrossEncoder("synthetic", "local", root, backbone=f["backbone"]())
                return train_ranker.train(options, factory, f["tokenizer"])
            with self.assertRaisesRegex(ValueError, "split/provenance"):
                run(args, train_function=training)


if __name__ == "__main__":
    unittest.main()
