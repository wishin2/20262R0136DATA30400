"""Backup tests contain fabricated IDs, checkpoints and notebook output only."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from backup_final import MODELS, backup, digest
from verify_backup import verify


class BackupTests(unittest.TestCase):
    def fixture(self, root):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        final = root / "artifacts/fusion_final"
        final.mkdir(parents=True)
        submission = final / "TEST_final.csv"
        submission.write_text("synthetic final CSV\n")
        write(final / "run.json", {"status": "completed", "submission_created": True,
              "submission_file": submission.name, "submission_sha256": digest(submission)})
        for folder in ("bm25_baseline", "dense_supervised", "ranker_adapted"):
            base = root / "artifacts" / folder
            base.mkdir()
            hashes = {}
            for name in ("validation_candidates.csv", "test_candidates.csv"):
                (base / name).write_text("fabricated IDs\n")
                hashes[name] = digest(base / name)
            write(base / "run.json", {"status": "completed", "output_sha256": hashes})
        for relative in MODELS.values():
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fabricated checkpoint, not a real torch object")
            write(path.with_suffix(".pt.sha256.json"), {"sha256": digest(path)})
        (root / "catalog.json").write_text("excluded private data marker")
        (root / ".env").write_text("EXCLUDED_SECRET=synthetic")
        write(root / "Example.ipynb", {"cells": [{"cell_type": "code", "source": ["print(1)"],
              "outputs": [{"text": "excluded notebook output"}], "execution_count": 1}]})

    def test_backup_restore_and_exclusions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            root.mkdir()
            self.fixture(root)
            output = Path(temporary) / "backup"
            backup(root, output, "TEST")
            self.assertEqual(len(list(output.iterdir())), 6)
            restored = Path(temporary) / "restore"
            verify(output, restored)
            self.assertTrue((restored / "artifacts/ranker_adapted_training/best.pt").exists())
            self.assertFalse((restored / "catalog.json").exists())
            self.assertFalse((restored / ".env").exists())
            notebook = json.loads((restored / "Example.ipynb").read_text())
            self.assertEqual(notebook["cells"][0]["outputs"], [])
            with self.assertRaisesRegex(ValueError, "previous backups"):
                backup(root, output, "TEST")
            with (output / "model_retriever.zip").open("ab") as stream:
                stream.write(b"download corruption")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify(output)

    def test_checkpoint_corruption_stops_before_backup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            root.mkdir()
            self.fixture(root)
            (root / next(iter(MODELS.values()))).write_bytes(b"corruption")
            output = Path(temporary) / "backup"
            with self.assertRaisesRegex(ValueError, "Checkpoint integrity"):
                backup(root, output, "TEST")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
