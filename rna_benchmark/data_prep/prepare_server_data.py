#!/usr/bin/env python3
"""Headless server-side post-download preparation for Phase 1A & 1B datasets.

Runs 100% on the Linux GPU server after `download_datasets.py` to prepare:
  - T07 (`rnaloc_mirna`): splits `miTrain.pkl` (9:1 homology-aware) into `rnaloc_mirna_split/{train,val}.csv`
    while leaving `miTest.pkl` completely untouched for test evaluation.
  - T08 (`allocator_msl`): unpacks `Allocator-main.zip`, parses the 6-compartment FASTA records,
    and writes deterministic `train.csv / val.csv / test.csv` (13,838 / 1,730 / 1,730).
  - T09 (`mrnabench_te`), T10 (`mrnabench_mrl`), T11 (`persist_halflife`): executes 80% sequence
    homology clustering (`homology_split.py`) to produce leak-free 8:1:1 `train/val/test.csv`.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from data_prep.homology_split import (  # noqa: E402
    _cluster_kmer_jaccard,
    assign_clusters_to_splits,
    run_homology_split,
)
from src.datasets import _load_raw_dataframe, canonicalize_rna_sequence  # noqa: E402
from src.utils import compute_sha256, save_json  # noqa: E402


def prepare_rnaloc_mirna(data_root: Path, seed: int = 42) -> None:
    src_pkl = data_root / "rnaloc_mirna" / "miTrain.pkl"
    out_dir = data_root / "rnaloc_mirna_split"
    if not src_pkl.exists():
        print(f"[SKIP] {src_pkl} not found.")
        return
    if (out_dir / "train.csv").exists() and (out_dir / "val.csv").exists():
        print(f"[SKIP] {out_dir} already prepared.")
        return

    df = _load_raw_dataframe(src_pkl)
    seqs = [canonicalize_rna_sequence(s) for s in df["sequence"].tolist()]
    clusters = _cluster_kmer_jaccard(seqs, min_seq_id=0.80, k=5)
    # 90% train / 10% val (test is the official independent miTest.pkl!)
    splits = assign_clusters_to_splits(clusters, ratios=(0.9, 0.1, 0.0), seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.iloc[splits["train"]].reset_index(drop=True).to_csv(out_dir / "train.csv", index=False)
    df.iloc[splits["val"]].reset_index(drop=True).to_csv(out_dir / "val.csv", index=False)
    save_json(
        {
            "source": str(src_pkl),
            "source_sha256": compute_sha256(src_pkl),
            "train_rows": len(splits["train"]),
            "val_rows": len(splits["val"]),
        },
        out_dir / "split_manifest.json",
    )
    print(f"[OK] Prepared T07 rnaloc_mirna_split ({len(splits['train'])} train / {len(splits['val'])} val)")


def prepare_allocator_msl(data_root: Path, seed: int = 42) -> None:
    zip_path = data_root / "allocator_msl" / "Allocator-main.zip"
    out_dir = data_root / "allocator_msl"
    if not zip_path.exists():
        print(f"[SKIP] {zip_path} not found.")
        return
    if (out_dir / "train.csv").exists() and (out_dir / "test.csv").exists():
        print(f"[SKIP] {out_dir}/train.csv already prepared.")
        return

    compartments = ["Nucleus", "Exosome", "Cytosol", "Ribosome", "Membrane", "ER"]
    rows: List[Dict[str, object]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        fasta_candidates = [
            n for n in zf.namelist() if n.endswith("records_shuffled.fasta") or n.endswith(".fasta")
        ]
        if not fasta_candidates:
            raise FileNotFoundError(f"No FASTA file found inside {zip_path}")
        target_member = next(
            (n for n in fasta_candidates if "records_shuffled.fasta" in n), fasta_candidates[0]
        )
        text = zf.read(target_member).decode("utf-8", errors="replace")

    header = ""
    seq_lines: List[str] = []

    def _flush_record(hdr: str, s_parts: List[str]) -> None:
        if not hdr or not s_parts:
            return
        seq = canonicalize_rna_sequence("".join(s_parts))
        # Allocator FASTA headers encode binary 6-label strings such as `101000` or comma-separated digits
        m = re.search(r"([01]{6})", hdr)
        if m:
            bits = [int(ch) for ch in m.group(1)]
        else:
            nums = re.findall(r"(?<![A-Za-z0-9])[01](?![A-Za-z0-9])", hdr)
            if len(nums) < 6:
                return
            bits = [int(x) for x in nums[-6:]]
        rec: Dict[str, object] = {"header": hdr, "sequence": seq}
        for cname, b in zip(compartments, bits):
            rec[cname] = b
        rows.append(rec)

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            _flush_record(header, seq_lines)
            header = line[1:]
            seq_lines = []
        else:
            seq_lines.append(line)
    _flush_record(header, seq_lines)

    if not rows:
        raise ValueError(f"Could not parse 6-label FASTA records from {zip_path}")

    df = pd.DataFrame(rows)
    n = len(df)
    # Match RNA-Scope mSL / Allocator 8:1:1 split on `records_shuffled.fasta`
    rng = np.random.default_rng(seed)
    perm = np.arange(n)
    if "shuffled" not in target_member:
        rng.shuffle(perm)
    n_train = int(round(n * 0.8))
    n_val = (n - n_train) // 2

    df.iloc[perm[:n_train]].to_csv(out_dir / "train.csv", index=False)
    df.iloc[perm[n_train : n_train + n_val]].to_csv(out_dir / "val.csv", index=False)
    df.iloc[perm[n_train + n_val :]].to_csv(out_dir / "test.csv", index=False)
    print(f"[OK] Prepared T08 allocator_msl ({n_train} / {n_val} / {n - n_train - n_val})")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare downloaded RNA datasets on Linux server")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--min_seq_id", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data_root = Path(args.data_root)
    prepare_rnaloc_mirna(data_root, seed=args.seed)
    prepare_allocator_msl(data_root, seed=args.seed)

    parquet_tasks = [
        ("mrnabench_te/te_human.parquet", "mrnabench_te_split"),
        ("mrnabench_mrl/mrl-sugimoto.parquet", "mrnabench_mrl_split"),
        ("persist_halflife/mrl-hl-lbkwk.parquet", "persist_halflife_split"),
    ]
    for rel_in, rel_out in parquet_tasks:
        in_file = data_root / rel_in
        out_dir = data_root / rel_out
        if not in_file.exists():
            print(f"[SKIP] {in_file} not found.")
            continue
        if (out_dir / "train.csv").exists():
            print(f"[SKIP] {out_dir} already split.")
            continue
        manifest = run_homology_split(
            input_path=in_file,
            output_dir=out_dir,
            seq_col="sequence",
            min_seq_id=args.min_seq_id,
            seed=args.seed,
        )
        print(f"[OK] Homology-split {rel_in} -> {out_dir} ({manifest['total_clusters']} clusters)")


if __name__ == "__main__":
    main()
