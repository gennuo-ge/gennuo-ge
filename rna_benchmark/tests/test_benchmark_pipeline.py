"""End-to-end automated tests for the Strict Multi-Model RNA Benchmark framework."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from data_prep.homology_split import run_homology_split  # noqa: E402
from scripts.aggregate_results import collect_results, render_markdown_tables  # noqa: E402
from scripts.run_sweep import run_strict_track  # noqa: E402
from src.datasets import apply_length_policy, canonicalize_rna_sequence, read_data  # noqa: E402


def _random_rna(rng: np.random.Generator, length: int) -> str:
    return "".join(rng.choice(["A", "U", "C", "G"], size=length))


def test_canonicalize_and_head_tail_truncation():
    assert canonicalize_rna_sequence("  xxauCgtn ") == "NNAUCGUN"
    seq = "A" * 50 + "C" * 100 + "G" * 50  # len 200
    proc, cov = apply_length_policy(seq, max_seq_len=100, trunc_strategy="head_tail")
    assert len(proc) == 100
    assert proc == ("A" * 50 + "G" * 50)
    assert pytest.approx(cov) == 0.5


def test_rnaloc_multistream_pickle_and_mirror_rewrite(tmp_path: Path):
    import pickle
    from data_prep.download_datasets import _candidate_urls
    from data_prep.prepare_server_data import prepare_rnaloc_mirna

    rnaloc_dir = tmp_path / "rnaloc_mirna"
    rnaloc_dir.mkdir(parents=True)
    seqs = ["AUCGAUCGAUCGAUCGAUCG" + ("A" * i) for i in range(20)]
    metas = [f"meta_{i}" for i in range(20)]
    labels = [i % 2 for i in range(20)]

    with open(rnaloc_dir / "miTrain.pkl", "wb") as f:
        pickle.dump(seqs, f)
        pickle.dump(metas, f)
        pickle.dump(labels, f)

    d, stats = read_data(rnaloc_dir / "miTrain.pkl", seq_col="sequence", label_cols=["label"])
    assert stats.num_samples == 20
    assert d["label"] == labels

    prepare_rnaloc_mirna(tmp_path, seed=42)
    assert (tmp_path / "rnaloc_mirna_split" / "train.csv").exists()
    assert (tmp_path / "rnaloc_mirna_split" / "val.csv").exists()

    # Verify mirror URL priority & rewriting for domestic intranet servers
    entry = {
        "url": "https://drive.usercontent.google.com/download?id=abc",
        "hf_mirror_url": "https://huggingface.co/datasets/jiahaozhang2003/beacon-isoform/resolve/main/val.csv",
        "md5": "67dd1e6750080e90fe9bd5798ad6c407",
    }
    urls, md5 = _candidate_urls(
        entry,
        prefer_hf_mirror=True,
        hf_endpoint="https://hf-mirror.com",
    )
    assert md5 == "67dd1e6750080e90fe9bd5798ad6c407"
    assert urls[0].startswith("https://hf-mirror.com/datasets/jiahaozhang2003/")

    gh_urls, _ = _candidate_urls(
        {"url": "https://raw.githubusercontent.com/CSUBioGroup/RNALoc-LM/main/data/miTest.pkl"},
        gh_proxy="https://ghfast.top",
    )
    assert gh_urls[0] == "https://ghfast.top/https://raw.githubusercontent.com/CSUBioGroup/RNALoc-LM/main/data/miTest.pkl"


def test_task_model_matrix_integrity():
    import yaml
    from scripts.run_recommended_matrix import resolve_task_models

    matrix_path = BENCH_ROOT / "configs" / "task_model_matrix.yaml"
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))

    # Ensure zero CRISPR tasks in foundational matrix
    for tk, tv in matrix["tasks"].items():
        assert "crispr" not in tk.lower() and "crispr" not in tv["config"].lower()
        task_cfg_path = BENCH_ROOT / tv["config"]
        assert task_cfg_path.exists(), f"Missing task config: {task_cfg_path}"

        all_models = resolve_task_models(matrix, tk, env_group="all")
        unirna_models = resolve_task_models(matrix, tk, env_group="unirna")
        hf_models = resolve_task_models(matrix, tk, env_group="hf_rna")
        assert set(all_models) == (set(unirna_models) | set(hf_models))
        for m in all_models:
            m_path = BENCH_ROOT / "configs" / "models" / f"{m}.yaml"
            assert m_path.exists(), f"Missing model config: {m_path}"


def test_beacon_modification_space_separated_and_center_a_filter(tmp_path: Path):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(40):
        left = _random_rna(rng, 50)
        center = "A" if i < 25 else "C"
        right = _random_rna(rng, 50)
        labels = [int((i + c) % 2) for c in range(12)]
        rows.append({"sequence": left + center + right, "label": " ".join(map(str, labels))})

    csv_path = tmp_path / "modif.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # 1) T06: 12-class multi_label
    d12, s12 = read_data(csv_path, space_separated_labels=True)
    assert s12.num_samples == 40
    assert len(d12["label"][0]) == 12

    # 2) T05: center-A filter + index 7 (hm6A)
    dm6a, sm6a = read_data(
        csv_path,
        space_separated_labels=True,
        filter_center_base="A",
        select_label_idx=7,
    )
    assert sm6a.num_samples == 25
    assert isinstance(dm6a["label"][0], float)


def test_homology_split_prevents_homolog_leakage(tmp_path: Path):
    rng = np.random.default_rng(7)
    records = []
    # Create 15 distinct founder sequences (len 120), each with 4 single-nt mutants (60 total)
    for fam in range(15):
        founder = list(_random_rna(rng, 120))
        for mut in range(4):
            seq = founder.copy()
            seq[mut * 5] = "A" if seq[mut * 5] != "A" else "G"
            records.append({"sequence": "".join(seq), "target": float(fam) + 0.1 * mut, "family": fam})

    src_csv = tmp_path / "unsplit.csv"
    pd.DataFrame(records).to_csv(src_csv, index=False)

    out_dir = tmp_path / "split_out"
    manifest = run_homology_split(
        input_path=src_csv,
        output_dir=out_dir,
        seq_col="sequence",
        min_seq_id=0.80,
        backend="kmer_jaccard",
        seed=42,
    )
    assert manifest["total_samples"] == 60

    tr_fams = set(pd.read_csv(out_dir / "train.csv")["family"])
    va_fams = set(pd.read_csv(out_dir / "val.csv")["family"])
    te_fams = set(pd.read_csv(out_dir / "test.csv")["family"])
    # Mutant homologs from the same founder must never cross train/val/test boundaries!
    assert not (tr_fams & va_fams)
    assert not (tr_fams & te_fams)
    assert not (va_fams & te_fams)


def test_dual_track_sweep_and_leaderboard_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(123)
    for split, n in [("train", 48), ("val", 16), ("test", 16)]:
        seqs = [_random_rna(rng, 80) for _ in range(n)]
        # Synthetic GC-content signal + noise
        targets = [sum(1 for c in s if c in ("G", "C")) / 80.0 * 10.0 for s in seqs]
        # BEACON Isoform 4-col layout: [id, seq, label, extra]
        df = pd.DataFrame({"id": range(n), "seq": seqs, "val": targets, "extra": 0})
        df.to_csv(tmp_path / f"{split}.csv", index=False)

    base_cfg = {
        "task_id": "T_synth_reg",
        "task_name": "Synthetic GC Regression",
        "task_type": "reg",
        "primary_metric": "r2",
        "do_norm": True,
        "train_csv_path": str(tmp_path / "train.csv"),
        "val_csv_path": str(tmp_path / "val.csv"),
        "infer_csv_path": str(tmp_path / "test.csv"),
        "seq_col_idx": 1,
        "label_col_indices": [2],
        "model_id": "onehot_cnn",
        "model_family": "baseline_scratch",
        "encoder_type": "onehot_cnn",
        "is_pretrained": False,
        "hidden_dim": 32,
        "num_layers": 2,
        "max_seq_len": 60,  # Force head_tail truncation (60/80 = 75% coverage)
        "trunc_strategy": "head_tail",
        "batch_size": 16,
        "num_epochs": 3,
        "patience": 2,
        "gpu": -1,
        "disable_tqdm": True,
        "embedding_cache_dir": str(tmp_path / "emb_cache"),
    }

    out_root = tmp_path / "outputs"
    lr_grid = [{"head_lr": 1e-3, "base_lr": 1e-3}, {"head_lr": 5e-3, "base_lr": 5e-3}]

    # Run Track A (frozen_probe with SHA-256 embedding cache) and Track B (full_ft)
    rep_probe = run_strict_track(
        base_cfg, track="frozen_probe", seeds=[0, 1], output_root=str(out_root), lr_grid_override=lr_grid
    )
    rep_ft = run_strict_track(
        base_cfg, track="full_ft", seeds=[0, 1], output_root=str(out_root), lr_grid_override=lr_grid
    )

    assert pytest.approx(rep_probe["mean_token_coverage"]) == 0.75
    assert "r2" in rep_ft["test_metrics_agg"]
    assert len(rep_ft["test_metrics_agg"]["r2"]["values"]) == 2

    # Aggregate into Leaderboard
    rows = collect_results(out_root)
    assert len(rows) == 2
    df_lb = pd.DataFrame(rows)
    md = render_markdown_tables(df_lb)
    assert "T_synth_reg" in md
    assert "75.0%" in md
    # Verify JSON serializability of benchmark_result.json
    saved = json.loads((out_root / "T_synth_reg" / "onehot_cnn" / "full_ft" / "benchmark_result.json").read_text())
    assert saved["provenance"]["test_sha256"] != ""


def test_multilabel_12class_pipeline(tmp_path: Path):
    rng = np.random.default_rng(99)
    for split, n in [("train", 32), ("val", 16), ("test", 16)]:
        seqs = [_random_rna(rng, 101) for _ in range(n)]
        labels = [" ".join(str(int(rng.integers(0, 2))) for _ in range(12)) for _ in range(n)]
        pd.DataFrame({"sequence": seqs, "label": labels}).to_csv(tmp_path / f"{split}.csv", index=False)

    cfg = {
        "task_id": "T06_mock",
        "task_name": "Mock 12-Class Modification",
        "task_type": "multi_label",
        "primary_metric": "mean_auroc",
        "train_csv_path": str(tmp_path / "train.csv"),
        "val_csv_path": str(tmp_path / "val.csv"),
        "infer_csv_path": str(tmp_path / "test.csv"),
        "space_separated_labels": True,
        "model_id": "kmer_mlp",
        "model_family": "baseline_scratch",
        "encoder_type": "kmer_mlp",
        "k": 3,
        "hidden_dim": 32,
        "batch_size": 16,
        "num_epochs": 2,
        "gpu": -1,
        "disable_tqdm": True,
        "embedding_cache_dir": str(tmp_path / "emb_cache"),
    }
    rep = run_strict_track(
        cfg,
        track="full_ft",
        seeds=[0],
        output_root=str(tmp_path / "outputs"),
        lr_grid_override=[{"base_lr": 1e-3, "head_lr": 1e-3}],
    )
    assert "hm6A_auroc" in rep["test_metrics_agg"]
    assert "mean_auroc" in rep["test_metrics_agg"]
