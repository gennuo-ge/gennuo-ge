"""Reproducibility, hashing, logging, and checkpoint utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_sha256(file_path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file for dataset/split provenance."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def setup_logging(output_dir: str | Path, log_name: str = "run") -> None:
    """Configure root logger to write to both stdout and output_dir/<log_name>.log."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, f"{log_name}.log")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # Clear pre-existing handlers so sequential sweeps log to the active directory
    for handler in list(root.handlers):
        root.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Atomically write JSON with UTF-8 indentation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    scaler: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
    head_only: bool = False,
) -> None:
    """Save full model or probe-head-only checkpoint alongside optional StandardScaler."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state_dict = model.head.state_dict() if head_only else model.state_dict()
    payload = {
        "head_only": head_only,
        "model_state_dict": state_dict,
        "scaler": scaler,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str | Path,
) -> tuple[Any, Dict[str, Any]]:
    """Load checkpoint compatible with both Uni-RNA property format and head-only probes."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_path}")

    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint payload type: {type(ckpt)}")

    head_only = ckpt.get("head_only", False)
    state_dict = ckpt.get("model", ckpt.get("model_state_dict"))
    if state_dict is None:
        raise KeyError(f"No 'model' or 'model_state_dict' key in {ckpt_path}")

    if head_only:
        res = model.head.load_state_dict(state_dict, strict=True)
    else:
        res = model.load_state_dict(state_dict, strict=True)

    logging.info("Loaded checkpoint from %s (head_only=%s): %s", ckpt_path, head_only, res)
    return ckpt.get("scaler", None), ckpt.get("metadata", {})
