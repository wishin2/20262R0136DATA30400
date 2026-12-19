"""Shared random seeds, execution environment, and code fingerprints."""
import importlib.util
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import scipy

from .data import sha256_file


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def environment_info() -> dict:
    root = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        commit = result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "git_commit": commit,
        "source_sha256": {
            str(path.relative_to(root)): sha256_file(path)
            for path in sorted(root.glob("src/*.py"))
        },
    }
