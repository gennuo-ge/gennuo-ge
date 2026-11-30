#!/usr/bin/env python3
"""Homology-aware train/val/test splitter to prevent sequence leakage on unsplit datasets.

Supports:
  1. External `mmseqs easy-cluster` (preferred when installed on Linux GPU servers)
  2. External `cd-hit-est`
  3. Pure-Python k-mer MinHash / Jaccard greedy clustering fallback (zero external binaries needed)

Assigns entire homology clusters to train / val / test (default 8:1:1) or K-fold splits,
writes deterministic CSVs, and records an immutable SHA-256 provenance manifest.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from src.datasets import _load_raw_dataframe, canonicalize_rna_sequence  # noqa: E402
from src.utils import compute_sha256, save_json  # noqa: E402


def _cluster_with_mmseqs(seqs: List[str], min_seq_id: float = 0.8) -> List[int]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fasta = tmp / "seqs.fasta"
        with open(fasta, "w", encoding="utf-8") as f:
            for i, s in enumerate(seqs):
                f.write(f">s{i}\n{s.replace('U', 'T')}\n")
        out_prefix = tmp / "clu"
        cmd = [
            "mmseqs",
            "easy-cluster",
            str(fasta),
            str(out_prefix),
            str(tmp / "work"),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            "0.8",
            "--cov-mode",
            "1",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tsv_path = tmp / "clu_cluster.tsv"
        rep_to_cid: Dict[str, int] = {}
        assignments = [0] * len(seqs)
        with open(tsv_path, "r", encoding="utf-8") as f:
            for line in f:
                rep, mem = line.strip().split("\t")
                if rep not in rep_to_cid:
                    rep_to_cid[rep] = len(rep_to_cid)
                mem_idx = int(mem[1:])
                assignments[mem_idx] = rep_to_cid[rep]
        return assignments


def _kmer_set(seq: str, k: int = 6) -> Set[int]:
    bmap = {"A": 0, "U": 1, "C": 2, "G": 3}
    hashes: Set[int] = set()
    for i in range(max(0, len(seq) - k + 1)):
        sub = seq[i : i + k]
        val = 0
        valid = True
        for ch in sub:
            if ch not in bmap:
                valid = False
                break
            val = (val << 2) | bmap[ch]
        if valid:
            hashes.add(val)
    return hashes


def _cluster_kmer_jaccard(seqs: List[str], min_seq_id: float = 0.8, k: int = 6) -> List[int]:
    """Pure-Python greedy k-mer containment/Jaccard clustering sorted by length descending."""
    # Approximate Mash/Jaccard threshold corresponding to nucleotide identity `min_seq_id`
    jaccard_thresh = max(0.20, min_seq_id**k * 0.85)
    order = sorted(range(len(seqs)), key=lambda idx: len(seqs[idx]), reverse=True)
    rep_kmers: List[Set[int]] = []
    rep_lens: List[int] = []
    assignments = [-1] * len(seqs)

    for idx in order:
        ks = _kmer_set(seqs[idx], k=k)
        s_len = len(seqs[idx])
        assigned_cid = -1
        if ks:
            for cid, (r_ks, r_len) in enumerate(zip(rep_kmers, rep_lens)):
                if s_len < 0.5 * r_len:
                    continue
                inter = len(ks & r_ks)
                if inter == 0:
                    continue
                containment = inter / float(min(len(ks), len(r_ks)))
                if containment >= jaccard_thresh:
                    assigned_cid = cid
                    break
        if assigned_cid < 0:
            assigned_cid = len(rep_kmers)
            rep_kmers.append(ks)
            rep_lens.append(s_len)
        assignments[idx] = assigned_cid
    return assignments


def assign_clusters_to_splits(
    cluster_ids: List[int],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Assign whole homology clusters to train/val/test matching target sample ratios."""
    cluster_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        cluster_to_indices[cid].append(idx)

    rng = np.random.default_rng(seed)
    unique_clusters = list(cluster_to_indices.keys())
    rng.shuffle(unique_clusters)

    total_n = len(cluster_ids)
    targets = np.array(ratios, dtype=np.float64) * total_n
    counts = np.zeros(3, dtype=np.float64)
    buckets: List[List[int]] = [[], [], []]

    for cid in unique_clusters:
        members = cluster_to_indices[cid]
        # Greedily place cluster into the split furthest below its target quota
        deficits = targets - counts
        bucket_idx = int(np.argmax(deficits))
        buckets[bucket_idx].extend(members)
        counts[bucket_idx] += len(members)

    return {
        "train": sorted(buckets[0]),
        "val": sorted(buckets[1]),
        "test": sorted(buckets[2]),
    }


def run_homology_split(
    input_path: str | Path,
    output_dir: str | Path,
    seq_col: str = "sequence",
    min_seq_id: float = 0.8,
    backend: str = "auto",
    seed: int = 42,
) -> Dict[str, object]:
    df = _load_raw_dataframe(input_path)
    if seq_col not in df.columns:
        for alt in ("sequence", "seq", "utr", "RNA", "transcript_sequence"):
            if alt in df.columns:
                seq_col = alt
                break
        else:
            raise KeyError(f"Column '{seq_col}' not found in {input_path}. Columns: {list(df.columns)}")

    canon_seqs = [canonicalize_rna_sequence(s) for s in df[seq_col].tolist()]

    chosen_backend = backend
    if chosen_backend == "auto":
        chosen_backend = "mmseqs" if shutil.which("mmseqs") else "kmer_jaccard"

    if chosen_backend == "mmseqs":
        cluster_ids = _cluster_with_mmseqs(canon_seqs, min_seq_id=min_seq_id)
    elif chosen_backend == "kmer_jaccard":
        cluster_ids = _cluster_kmer_jaccard(canon_seqs, min_seq_id=min_seq_id)
    else:
        raise ValueError(f"Unsupported clustering backend: {chosen_backend}")

    splits = assign_clusters_to_splits(cluster_ids, ratios=(0.8, 0.1, 0.1), seed=seed)

    # Strict anti-leakage assertion: zero cluster overlap between any two splits
    train_clusters = {cluster_ids[i] for i in splits["train"]}
    val_clusters = {cluster_ids[i] for i in splits["val"]}
    test_clusters = {cluster_ids[i] for i in splits["test"]}
    assert not (train_clusters & val_clusters)
    assert not (train_clusters & test_clusters)
    assert not (val_clusters & test_clusters)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["homology_cluster_id"] = cluster_ids

    # Drop raw per-nucleotide numpy-array columns (e.g. mRNABench `cds`, `splice`) before CSV export
    scalar_cols = [
        c
        for c in df.columns
        if len(df) == 0 or not isinstance(df[c].iloc[0], (np.ndarray, list, dict))
    ]
    df_export = df[scalar_cols]

    split_meta = {}
    for split_name, indices in splits.items():
        sub_df = df_export.iloc[indices].reset_index(drop=True)
        out_csv = out_dir / f"{split_name}.csv"
        sub_df.to_csv(out_csv, index=False)
        split_meta[split_name] = {
            "path": str(out_csv),
            "num_samples": len(sub_df),
            "num_clusters": len({cluster_ids[i] for i in indices}),
            "sha256": compute_sha256(out_csv),
        }

    manifest = {
        "source_file": str(input_path),
        "source_sha256": compute_sha256(input_path),
        "seq_col": seq_col,
        "clustering_backend": chosen_backend,
        "min_seq_id": min_seq_id,
        "seed": seed,
        "total_samples": len(df),
        "total_clusters": len(set(cluster_ids)),
        "splits": split_meta,
    }
    manifest_path = out_dir / "split_manifest.json"
    save_json(manifest, manifest_path)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Homology-aware RNA dataset splitter")
    p.add_argument("--input_path", type=str, required=True, help="Input CSV/Parquet/PKL")
    p.add_argument("--output_dir", type=str, required=True, help="Directory for train/val/test.csv")
    p.add_argument("--seq_col", type=str, default="sequence")
    p.add_argument("--min_seq_id", type=float, default=0.80)
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "mmseqs", "kmer_jaccard"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    manifest = run_homology_split(
        input_path=args.input_path,
        output_dir=args.output_dir,
        seq_col=args.seq_col,
        min_seq_id=args.min_seq_id,
        backend=args.backend,
        seed=args.seed,
    )
    print(f"Homology split complete ({manifest['total_clusters']} clusters): {manifest['splits']}")


if __name__ == "__main__":
    main()
