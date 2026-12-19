"""Synthetic ID/rank-only tests; no course reviews or model downloads."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import sha256_file, write_json
from src.evaluation import recall_at_k, write_predictions
from tune_fusion import (configurations, pack_rankings, parser, recall_from_scores,
                         run, scores_for, top_predictions)


class FusionTests(unittest.TestCase):
    def test_vectorized_metric_matches_explicit_ranking_with_missing_gold(self):
        ids = [f"p{i}" for i in range(25)]
        index = {item: i for i, item in enumerate(ids)}
        rankings = [[ids[:20], list(reversed(ids[:20]))],
                    [list(reversed(ids[:20])), ids[:20]], [ids[:20], ids[:20]]]
        items, ranks = pack_rankings(rankings, index, 15)
        for config in configurations()[::7]:
            scores = scores_for(items, ranks, config)
            predicted = top_predictions(items, scores, ids)
            gold = {"q0": "p12", "q1": "p24"}
            expected = recall_at_k(gold, dict(zip(gold, predicted)), (10,))["recall@10"]
            actual = recall_from_scores(items, scores, [index[item] for item in gold.values()])
            self.assertEqual(expected, actual)

    def test_ranker_only_preserves_top10_and_ties_are_catalog_order(self):
        ids = [f"p{i}" for i in range(20)]
        ranking = list(reversed(ids))
        items, ranks = pack_rankings([[ranking], [ids], [ids]], {item: i for i, item in enumerate(ids)}, 15)
        predicted = top_predictions(items, scores_for(items, ranks, configurations()[0]), ids)
        self.assertEqual(predicted, [ranking[:10]])
        scores = np.ones_like(items, dtype=float)
        self.assertEqual(top_predictions(items, scores, ids), [ids[:10]])

    def fixture(self, root, gold_item):
        data = root / "data"
        data.mkdir()
        ids = [f"p{i}" for i in range(20)]
        valid_ids, test_ids = ["v0", "v1"], ["t0", "t1"]
        for name, value in {
            "catalog.json": [{"item_id": item} for item in ids],
            # Labels only prove the fusion code has no dependency on review text.
            "train_gold.json": [{"query_id": qid, "item_id": gold_item} for qid in valid_ids],
            "test_queries.json": [{"query_id": qid} for qid in test_ids],
        }.items():
            write_json(data / name, value)
        (data / "category_taxonomy.txt").write_text("Synthetic\n")
        fingerprints = {path.name: sha256_file(path) for path in data.iterdir()}
        split = {"train_query_ids": ["unused_training_id"], "validation_query_ids": valid_ids}
        prepared = root / "prepared"
        prepared.mkdir()
        write_json(prepared / "split.json", split)
        write_json(prepared / "manifest.json", {"status": "completed", "signature": {
            "data_sha256": fingerprints, "rerank_k": 20, "candidate_k": 20}})
        ranker, bm25, dense = root / "ranker", root / "bm25", root / "dense"
        for name, folder in (("ranker", ranker), ("bm25", bm25), ("dense", dense)):
            folder.mkdir()
            ranking = ids if name == "ranker" else [gold_item] + [item for item in ids if item != gold_item]
            write_predictions(folder / "validation_candidates.csv", valid_ids, [ranking] * 2, set(ids), 20)
            write_predictions(folder / "test_candidates.csv", test_ids, [ranking] * 2, set(ids), 20)
            manifest = {"status": "completed", "data_sha256": fingerprints,
                        "output_sha256": {filename: sha256_file(folder / filename)
                                          for filename in ("validation_candidates.csv", "test_candidates.csv")},
                        "metrics": {"recall@10": float(gold_item in ranking[:10])}}
            if name == "ranker":
                manifest["training_signature"] = {"prepared_sha256": sha256_file(prepared / "manifest.json")}
            else:
                write_json(folder / "split.json", split)
            write_json(folder / "run.json", manifest)
        return parser().parse_args(["--data-dir", str(data), "--bm25-run", str(bm25), "--dense-run", str(dense),
                                     "--ranker-run", str(ranker), "--ranking-data", str(prepared),
                                     "--output-dir", str(root / "output"), "--student-id", "TEST"])

    def test_improved_validation_creates_valid_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.fixture(Path(temporary), "p12")
            result = run(args)
            self.assertTrue(result["submission_created"])
            self.assertGreater(result["best_validation_recall_at_10"], result["baseline_validation_recall_at_10"])
            self.assertTrue((args.output_dir / "TEST_final.csv").is_file())

    def test_no_improvement_still_writes_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.fixture(Path(temporary), "p0")
            result = run(args)
            self.assertTrue(result["submission_created"])
            self.assertFalse(result["meets_min_gain"])
            self.assertTrue((args.output_dir / "TEST_final.csv").is_file())


if __name__ == "__main__":
    unittest.main()
