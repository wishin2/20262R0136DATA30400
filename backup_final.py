"""Back up the completed final experiment without data, caches or credentials."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


RUN_FOLDERS = (
    "bm25_baseline", "dense_baseline", "ranking_data", "ranker_training",
    "ranker_baseline", "fusion_tuned", "retriever_training", "dense_supervised",
    "rerank_supervised", "ranking_adapted_data", "ranker_adapted_training",
    "ranker_adapted", "fusion_final",
)
MODELS = {
    "model_ranker_original.zip": "artifacts/ranker_training/best.pt",
    "model_retriever.zip": "artifacts/retriever_training/best.pt",
    "model_ranker_adapted.zip": "artifacts/ranker_adapted_training/best.pt",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_files(root):
    files = [p for p in root.iterdir() if p.is_file() and
             (p.suffix in {".py", ".sh", ".txt", ".md", ".ipynb"} or p.name == ".gitignore")]
    for folder in ("src", "tests"):
        files.extend((root / folder).glob("*.py"))
    for folder in ("docs", "results"):
        if (root / folder).exists():
            files.extend(p for p in (root / folder).rglob("*")
                         if p.is_file() and p.suffix in {".md", ".csv", ".json"})
    return sorted(set(files))


def make_zip(root, target, paths):
    """Stream each entry and check CRC; notebook outputs are deliberately stripped."""
    manifest = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(set(paths)):
            rel = str(path.relative_to(root))
            if path.suffix == ".ipynb":
                notebook = json.loads(path.read_text())
                for cell in notebook.get("cells", []):
                    if cell.get("cell_type") == "code":
                        cell.update(outputs=[], execution_count=None)
                payload = (json.dumps(notebook, ensure_ascii=False, indent=2) + "\n").encode()
                archive.writestr(rel, payload)
                manifest[rel] = hashlib.sha256(payload).hexdigest()
            else:
                archive.write(path, rel)
                manifest[rel] = digest(path)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"ZIP integrity check failed: {target.name}")
    print(f"Created {target.name}: {target.stat().st_size / 1024**2:.1f} MiB", flush=True)
    return manifest


def backup(root, output, student_id):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new/empty backup directory; previous backups are preserved")
    final = root / "artifacts/fusion_final/run.json"
    record = json.loads(final.read_text())
    if record.get("status") != "completed" or not record.get("submission_created"):
        raise ValueError("Final fusion is not complete or has no submission")
    submission = root / "artifacts/fusion_final" / record["submission_file"]
    if record["submission_file"] != f"{student_id}_final.csv" or digest(submission) != record["submission_sha256"]:
        raise ValueError("Final submission name/hash mismatch")
    required = [final, submission]
    for folder in ("bm25_baseline", "dense_supervised", "ranker_adapted"):
        base = root / "artifacts" / folder
        run = json.loads((base / "run.json").read_text())
        if run.get("status") != "completed":
            raise ValueError(f"Incomplete source run: {folder}")
        for name in ("validation_candidates.csv", "test_candidates.csv"):
            path = base / name
            if digest(path) != run["output_sha256"][name]:
                raise ValueError(f"Source candidate checksum mismatch: {folder}/{name}")
            required.append(path)
    for relative in MODELS.values():
        path = root / relative
        sidecar = path.with_suffix(".pt.sha256.json")
        if digest(path) != json.loads(sidecar.read_text())["sha256"]:
            raise ValueError(f"Checkpoint integrity failed: {relative}")
        required.extend((path, sidecar))
    need = sum(path.stat().st_size for path in required) + 512 * 1024**2
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(parent).free < need:
        raise ValueError("Insufficient disk space for backup; do not delete original models")
    output.mkdir(exist_ok=True)
    files = source_files(root)
    for folder in RUN_FOLDERS:
        base = root / "artifacts" / folder
        files.extend(p for p in base.glob("*") if p.is_file() and p.suffix in {".json", ".csv"})
    manifests = {"results_and_code.zip": make_zip(root, output / "results_and_code.zip", files)}
    for name, relative in MODELS.items():
        path = root / relative
        manifests[name] = make_zip(root, output / name, [path, path.with_suffix(".pt.sha256.json")])
    environment = {"python": sys.version, "platform": platform.platform(), "packages": {}}
    for name in ("torch", "numpy", "scipy", "transformers", "tokenizers", "huggingface-hub", "safetensors"):
        try:
            environment["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][name] = None
    device = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, check=False) if shutil.which("nvidia-smi") else None
    if device:
        environment["gpu"] = device.stdout.strip()
    (output / "backup_manifest.json").write_text(json.dumps({
        "format_version": 1, "archives": manifests, "environment": environment,
        "final_submission_sha256": digest(submission),
        "excluded": ["instructor dataset", "HF cache", "token and embedding caches", "last.pt", "notebook outputs"],
    }, ensure_ascii=False, indent=2) + "\n")
    checks = [f"{digest(path)}  {path.name}" for path in sorted(output.iterdir()) if path.is_file()]
    (output / "SHA256SUMS.txt").write_text("\n".join(checks) + "\n")
    print("Backup completed. Download all SIX files from:", output, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/ec2-user/SageMaker/backup_final_063460"))
    parser.add_argument("--student-id", default="2022190302")
    args = parser.parse_args()
    backup(args.project_dir, args.output_dir, args.student_id)
