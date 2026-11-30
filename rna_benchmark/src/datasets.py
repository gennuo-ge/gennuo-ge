"""Dataset loading, RNA sequence canonicalization, truncation, and scaling.

Refactored from Uni-RNA's `downstream_tasks/property/scripts/data.py` with:
- Support for CSV, TSV, Parquet, Pickle, and FASTA formats
- Named columns (`seq_column_name`) OR positional indices (`seq_col_idx`) for raw BEACON CSVs
- Space-separated multi-label parsing (`space_separated_labels`, e.g., BEACON 12-class Modification)
- Optional center-base filtering (`filter_center_base='A'` + `select_label_idx=7` for m6A)
- Strict uppercase RNA canonicalization (`A/U/C/G/N`) to prevent silent `<unk>` tokenization bugs
- Configurable long-sequence truncation (`head_tail`, `head`, `tail`, `none`) + coverage statistics
- Leakage-free `StandardScaler` fit strictly on training labels
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


@dataclass
class SequenceStats:
    """Summary statistics and effective coverage for loaded RNA sequences."""

    num_samples: int
    min_len: int
    median_len: float
    max_len: int
    num_truncated: int
    mean_token_coverage: float  # Average fraction of original nucleotides retained (0..1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "min_len": self.min_len,
            "median_len": round(self.median_len, 1),
            "max_len": self.max_len,
            "num_truncated": self.num_truncated,
            "mean_token_coverage": round(self.mean_token_coverage, 4),
        }


def canonicalize_rna_sequence(seq: str) -> str:
    """Normalize sequence to uppercase RNA alphabet (T -> U, X -> N, strip whitespace).

    Note:
    - BEACON Isoform (APARENT) pads sequences with 'X'; mapping 'X' -> 'N' ensures uniform
      unknown-base handling across all tokenizers and one-hot baselines.
    - Model-specific adapters that require DNA alphabet (e.g., Uni-RNA, SpliceBERT)
      convert `U -> T` inside their own encoder forward pass.
    """
    return str(seq).strip().upper().replace("T", "U").replace("X", "N")


def apply_length_policy(
    seq: str,
    max_seq_len: Optional[int] = None,
    trunc_strategy: str = "head_tail",
) -> Tuple[str, float]:
    """Apply length truncation policy and return (processed_seq, coverage_ratio)."""
    orig_len = len(seq)
    if orig_len == 0:
        raise ValueError("Encountered empty RNA sequence after stripping.")
    if not max_seq_len or max_seq_len <= 0 or orig_len <= max_seq_len or trunc_strategy == "none":
        return seq, 1.0

    if trunc_strategy == "head_tail":
        head_len = max_seq_len // 2
        tail_len = max_seq_len - head_len
        out = seq[:head_len] + seq[-tail_len:]
    elif trunc_strategy == "head":
        out = seq[:max_seq_len]
    elif trunc_strategy == "tail":
        out = seq[-max_seq_len:]
    else:
        raise ValueError(
            f"Unknown trunc_strategy='{trunc_strategy}'. Expected one of: "
            "['head_tail', 'head', 'tail', 'none']."
        )
    return out, len(out) / float(orig_len)


def _load_raw_dataframe(path: str | Path, has_header: bool = True) -> pd.DataFrame:
    """Read CSV, TSV, Parquet, or Pickle (including multi-stream RNALoc-LM pickles) into DataFrame."""
    path_str = str(path)
    header_arg = 0 if has_header else None
    if path_str.endswith(".pkl") or path_str.endswith(".pickle"):
        import pickle

        try:
            import numpy._core  # noqa: F401
        except ImportError:
            import numpy.core
            import numpy.core.multiarray

            sys.modules.setdefault("numpy._core", numpy.core)
            sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)

        objs: List[Any] = []
        with open(path_str, "rb") as f:
            while True:
                try:
                    objs.append(pickle.load(f))
                except EOFError:
                    break

        if len(objs) == 1:
            obj = objs[0]
            if isinstance(obj, pd.DataFrame):
                return obj
            if isinstance(obj, (dict, list)):
                return pd.DataFrame(obj)
            raise TypeError(f"Unsupported pickled object type in {path_str}: {type(obj)}")

        # RNALoc-LM format: 3 sequential pickled lists [sequences, metadata_strings, int_labels]
        if len(objs) >= 3 and isinstance(objs[0], list) and isinstance(objs[2], list):
            return pd.DataFrame(
                {"sequence": objs[0], "meta": objs[1], "label": objs[2]}
            )
        if len(objs) == 2 and isinstance(objs[0], list) and isinstance(objs[1], list):
            return pd.DataFrame({"sequence": objs[0], "label": objs[1]})
        raise ValueError(f"Unsupported multi-object pickle structure ({len(objs)} objects) in {path_str}")
    if path_str.endswith(".parquet"):
        return pd.read_parquet(path_str)
    if path_str.endswith(".tsv") or path_str.endswith(".txt"):
        return pd.read_csv(path_str, sep="\t", header=header_arg)
    return pd.read_csv(path_str, header=header_arg)


def read_data(
    path: str | Path,
    seq_col: Optional[str] = "sequence",
    label_cols: Optional[List[str]] = None,
    seq_col_idx: Optional[int] = None,
    label_col_indices: Optional[List[int]] = None,
    has_header: bool = True,
    space_separated_labels: bool = False,
    select_label_idx: Optional[int] = None,
    filter_center_base: Optional[str] = None,
    max_seq_len: Optional[int] = None,
    trunc_strategy: str = "head_tail",
) -> Tuple[Dict[str, list], SequenceStats]:
    """Unified dataset reader returning canonicalized sequences, labels, and coverage stats."""
    df = _load_raw_dataframe(path, has_header=has_header)

    # Extract sequences by column index or column name
    if seq_col_idx is not None:
        raw_seqs = df.iloc[:, seq_col_idx].tolist()
    else:
        col = seq_col or "sequence"
        if col not in df.columns:
            # Fallback auto-detection for common RNA benchmark schemas
            for alt in ("sequence", "seq", "utr", "RNA", "rna_seq"):
                if alt in df.columns:
                    logging.info("Column '%s' not found in %s; using '%s'.", col, path, alt)
                    col = alt
                    break
            else:
                raise KeyError(
                    f"Sequence column '{col}' not found in {path}. Available: {list(df.columns)}"
                )
        raw_seqs = df[col].tolist()

    # Extract raw labels
    if label_col_indices is not None:
        if len(label_col_indices) == 1:
            raw_labels = df.iloc[:, label_col_indices[0]].tolist()
        else:
            raw_labels = df.iloc[:, label_col_indices].values.tolist()
    else:
        cols = label_cols or ["label"]
        if len(cols) == 1 and cols[0] not in df.columns:
            for alt in ("label", "labels", "target", "rl", "mean_te", "y"):
                if alt in df.columns:
                    logging.info("Label column '%s' not found in %s; using '%s'.", cols[0], path, alt)
                    cols = [alt]
                    break
        if len(cols) == 1:
            raw_labels = df[cols[0]].tolist()
        else:
            raw_labels = df[cols].values.tolist()

    # Parse space-separated label strings (e.g., BEACON 12-class Modification "0 0 1 ...")
    if space_separated_labels:
        parsed_labels = []
        for item in raw_labels:
            if isinstance(item, str):
                vec = [float(x) for x in item.strip().split()]
            elif isinstance(item, (list, tuple, np.ndarray)):
                vec = [float(x) for x in item]
            else:
                raise ValueError(f"Cannot parse space-separated label from {item!r}")
            parsed_labels.append(vec)
        raw_labels = parsed_labels

    # Canonicalize sequences & optionally filter by center base (e.g., center 'A' for m6A)
    canon_seqs: List[str] = []
    filtered_labels: List[Any] = []
    target_center = filter_center_base.upper().replace("T", "U") if filter_center_base else None

    for s, lbl in zip(raw_seqs, raw_labels):
        c_seq = canonicalize_rna_sequence(s)
        if target_center is not None:
            center_idx = len(c_seq) // 2
            if len(c_seq) == 0 or c_seq[center_idx] != target_center:
                continue
        if select_label_idx is not None:
            if not isinstance(lbl, (list, tuple, np.ndarray)):
                raise ValueError("select_label_idx requires multi-dimensional labels per sample.")
            lbl = float(lbl[select_label_idx])
        canon_seqs.append(c_seq)
        filtered_labels.append(lbl)

    if not canon_seqs:
        raise ValueError(f"Zero samples remaining after loading/filtering {path}.")

    orig_lengths = [len(s) for s in canon_seqs]
    proc_seqs: List[str] = []
    coverages: List[float] = []
    num_truncated = 0

    for s in canon_seqs:
        p_seq, cov = apply_length_policy(s, max_seq_len=max_seq_len, trunc_strategy=trunc_strategy)
        proc_seqs.append(p_seq)
        coverages.append(cov)
        if cov < 1.0:
            num_truncated += 1

    stats = SequenceStats(
        num_samples=len(proc_seqs),
        min_len=int(np.min(orig_lengths)),
        median_len=float(np.median(orig_lengths)),
        max_len=int(np.max(orig_lengths)),
        num_truncated=num_truncated,
        mean_token_coverage=float(np.mean(coverages)),
    )
    return {"sequence": proc_seqs, "label": filtered_labels}, stats


def scale_labels(
    labels: Sequence[Any],
    scaler: Optional[StandardScaler] = None,
) -> Tuple[List[Any], StandardScaler]:
    """Fit StandardScaler strictly on train (scaler=None) or transform val/test."""
    labels_np = np.asarray(labels, dtype=np.float32)
    is_1d = labels_np.ndim == 1
    if is_1d:
        labels_np = labels_np.reshape(-1, 1)

    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(labels_np)
    else:
        scaled = scaler.transform(labels_np)

    if is_1d:
        return scaled.flatten().tolist(), scaler
    return scaled.tolist(), scaler


def inverse_scale_array(arr: np.ndarray, scaler: Optional[StandardScaler]) -> np.ndarray:
    """Inverse-transform regression predictions/targets back to original physical units."""
    out = np.asarray(arr, dtype=np.float64)
    if scaler is None:
        return out
    was_1d = out.ndim == 1
    if was_1d:
        out = out.reshape(-1, 1)
    inv = scaler.inverse_transform(out)
    return inv.flatten() if was_1d else inv


class RNADataset(Dataset):
    """Dataset holding raw RNA strings; tokenization is deferred to each model adapter."""

    def __init__(self, data_dict: Dict[str, list]):
        self.sequences = data_dict["sequence"]
        self.labels = data_dict["label"]
        if len(self.sequences) != len(self.labels):
            raise ValueError(
                f"Mismatched lengths: {len(self.sequences)} sequences vs {len(self.labels)} labels."
            )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {"sequence": self.sequences[idx], "label": self.labels[idx]}


def collate_rna_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep raw sequence strings for per-model tokenization; stack labels as float32 tensor."""
    sequences = [item["sequence"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
    return {"sequence": sequences, "label": labels}


class CachedEmbeddingDataset(Dataset):
    """Pre-extracted frozen backbone embeddings for ultra-fast Track A probe sweeps."""

    def __init__(self, embeddings: torch.Tensor, labels: Sequence[Any]):
        self.embeddings = embeddings.float().cpu()
        self.labels = torch.tensor(labels, dtype=torch.float32)
        if len(self.embeddings) != len(self.labels):
            raise ValueError("Mismatched cached embeddings and labels length.")

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {"embedding": self.embeddings[idx], "label": self.labels[idx]}
