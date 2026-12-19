"""Verify local backup downloads and restore archives into a NEW directory."""
import argparse
import hashlib
import zipfile
from pathlib import Path


def verify(directory, restore=None):
    directory = Path(directory).resolve()
    checked = 0
    for line in (directory / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name:
            raise ValueError("Unsafe checksum path")
        path = directory / name
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Download checksum mismatch: {name}")
        print("OK:", name, flush=True)
        checked += 1
    if checked != 5:
        raise ValueError("Expected four ZIPs and backup_manifest.json")
    if restore is not None:
        restore = Path(restore).resolve()
        if restore.exists() and any(restore.iterdir()):
            raise ValueError("Restore destination must be new/empty")
        restore.mkdir(parents=True, exist_ok=True)
        for path in sorted(directory.glob("*.zip")):
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    dest = (restore / name).resolve()
                    if not dest.is_relative_to(restore):
                        raise ValueError("Unsafe ZIP entry")
                if archive.testzip() is not None:
                    raise ValueError("ZIP CRC failed")
                archive.extractall(restore)
        print("Restored:", restore)
    print("Backup download verification passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--restore-dir", type=Path)
    args = parser.parse_args()
    verify(args.backup_dir, args.restore_dir)
