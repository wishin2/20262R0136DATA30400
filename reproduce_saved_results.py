"""Rebuild the final CSV from preserved rankings and verify the original hash.

This is an exact output check, not a replacement for model inference/training.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from src.data import read_json, sha256_file


def reproduce(data_dir, output_dir):
    root = Path(__file__).resolve().parent
    expected = read_json(root / "artifacts/fusion_final/run.json")
    config = expected["config"]
    command = [sys.executable, "-u", str(root / "tune_fusion.py"),
               "--data-dir", str(Path(data_dir).resolve()),
               "--output-dir", str(Path(output_dir).resolve())]
    for option, key in (("--ranker-run", "ranker_run"), ("--bm25-run", "bm25_run"),
                        ("--dense-run", "dense_run"), ("--ranking-data", "ranking_data")):
        source = Path(config[key])
        command += [option, str(source if source.is_absolute() else root / source)]
    command += ["--student-id", str(config["student_id"]), "--min-gain", str(config["min_gain"])]
    subprocess.run(command, cwd=root, check=True)
    actual = read_json(Path(output_dir) / "run.json")
    if not actual.get("submission_created"):
        raise ValueError("Restored results did not recreate a submission")
    if actual["selected_weights"] != expected["selected_weights"]:
        raise ValueError("Selected weights differ from the saved final experiment")
    submission = Path(output_dir) / actual["submission_file"]
    if sha256_file(submission) != expected["submission_sha256"]:
        raise ValueError("Reproduced CSV differs from the saved submission")
    print("Exact final CSV reproduction passed:", submission)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reproduced_final"))
    args = parser.parse_args()
    reproduce(args.data_dir, args.output_dir)
