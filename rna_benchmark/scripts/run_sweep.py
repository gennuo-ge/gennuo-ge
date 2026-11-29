#!/usr/bin/env python3
"""Strict Dual-Track Benchmark Orchestrator (Val LR Grid Search -> Locked Multi-Seed Test).

Guarantees zero test-set leakage:
  1. Searches the validation LR grid on `tune_seed` (default 0) using ONLY (train, val).
  2. Selects the optimal LR configuration strictly by `primary_metric` on validation.
  3. Runs `seeds` (default [0, 1, 2]) with the locked optimal LR (reusing `tune_seed` run).
  4. Evaluates each seed's best validation checkpoint ONCE on `infer_csv_path` (test).
  5. Writes `benchmark_result.json` with `mean ± std`, token coverage %, and SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from scripts.run_task import expand_data_root, load_yaml_dict  # noqa: E402
from src.engine import evaluate_on_test, train_and_validate  # noqa: E402
from src.metrics import DEFAULT_PRIMARY_METRIC, is_higher_better  # noqa: E402
from src.utils import save_json, setup_logging  # noqa: E402


DEFAULT_TRACK_GRIDS: Dict[str, List[Dict[str, float]]] = {
    "frozen_probe": [
        {"head_lr": 1e-4},
        {"head_lr": 5e-4},
        {"head_lr": 1e-3},
        {"head_lr": 5e-3},
    ],
    "full_ft": [
        {"base_lr": 1e-5, "head_lr": 5e-4},
        {"base_lr": 3e-5, "head_lr": 1e-3},
        {"base_lr": 1e-4, "head_lr": 1e-3},
    ],
}


def run_strict_track(
    base_cfg: Dict[str, Any],
    track: str,
    seeds: List[int],
    output_root: str,
    lr_grid_override: List[Dict[str, float]] | None = None,
) -> Dict[str, Any]:
    """Execute LR search + multi-seed evaluation for a single (task, model, track)."""
    cfg = copy.deepcopy(base_cfg)
    cfg["track"] = track
    cfg["freeze_backbone"] = track == "frozen_probe"

    tracks_block = cfg.get("tracks", {})
    track_spec = tracks_block.get(track, {}) if isinstance(tracks_block, dict) else {}
    for k, v in track_spec.items():
        if k != "lr_grid":
            cfg[k] = v

    # Allow model-specific override (e.g., smaller batch_size or custom full_ft LR grid for huge models)
    model_track_override = cfg.get(f"{track}_overrides", {})
    if isinstance(model_track_override, dict):
        for k, v in model_track_override.items():
            if k != "lr_grid":
                cfg[k] = v

    lr_grid = (
        lr_grid_override
        or model_track_override.get("lr_grid")
        or track_spec.get("lr_grid")
        or DEFAULT_TRACK_GRIDS[track]
    )

    task_id = cfg.get("task_id", "custom_task")
    model_id = cfg.get("model_id") or cfg.get("encoder_type", "model")
    track_dir = os.path.join(output_root, task_id, model_id, track)
    setup_logging(track_dir, log_name="sweep")

    logging.info("=" * 72)
    logging.info("Starting Strict Benchmark | task=%s | model=%s | track=%s", task_id, model_id, track)
    logging.info("Validation LR grid (%d candidates): %s", len(lr_grid), lr_grid)
    logging.info("Evaluation seeds: %s", seeds)
    logging.info("=" * 72)

    tune_seed = seeds[0]
    primary_metric = cfg.get("primary_metric") or DEFAULT_PRIMARY_METRIC.get(cfg.get("task_type", "reg"), "pearson")
    higher_better = is_higher_better(primary_metric)

    best_grid_idx = 0
    best_val_score = float("-inf") if higher_better else float("inf")
    best_params: Dict[str, float] = lr_grid[0]
    best_tune_val_summary: Dict[str, Any] | None = None
    grid_records: List[Dict[str, Any]] = []

    # Step 1: Validation hyperparameter search on tune_seed
    for idx, candidate in enumerate(lr_grid):
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg.update(candidate)
        trial_cfg["seed"] = tune_seed
        trial_cfg["output_dir"] = os.path.join(track_dir, "lr_search", f"cand_{idx}")

        logging.info("[LR Search %d/%d] Testing candidate=%s on seed=%d", idx + 1, len(lr_grid), candidate, tune_seed)
        val_summary = train_and_validate(trial_cfg)
        score = val_summary["best_val_score"]
        grid_records.append({"candidate_idx": idx, "params": candidate, "best_val_score": score})

        is_better = (score > best_val_score) if higher_better else (score < best_val_score)
        if is_better or best_tune_val_summary is None:
            best_val_score = score
            best_grid_idx = idx
            best_params = candidate
            best_tune_val_summary = val_summary

    setup_logging(track_dir, log_name="sweep_final")
    logging.info(
        "Locked optimal LR from validation: %s (cand_%d, val %s=%.5f)",
        best_params,
        best_grid_idx,
        primary_metric,
        best_val_score,
    )

    # Step 2: Multi-seed runs with locked hyperparameters + single-shot test evaluation
    seed_results: List[Dict[str, Any]] = []
    for s in seeds:
        seed_dir = os.path.join(track_dir, f"seed_{s}")
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.update(best_params)
        seed_cfg["seed"] = s
        seed_cfg["output_dir"] = seed_dir

        if s == tune_seed and best_tune_val_summary is not None:
            logging.info("[Seed %d] Reusing locked validation checkpoint from cand_%d", s, best_grid_idx)
            val_sum = best_tune_val_summary
        else:
            logging.info("[Seed %d] Training with locked params %s", s, best_params)
            val_sum = train_and_validate(seed_cfg)

        test_sum = None
        if seed_cfg.get("infer_csv_path"):
            test_sum = evaluate_on_test(seed_cfg, checkpoint_path=val_sum["best_ckpt_path"])

        seed_results.append(
            {
                "seed": s,
                "val_summary": val_sum,
                "test_summary": test_sum,
            }
        )

    # Step 3: Aggregate mean ± std across seeds
    agg_val: Dict[str, Dict[str, float]] = {}
    agg_test: Dict[str, Dict[str, float]] = {}

    if seed_results:
        val_keys = list(seed_results[0]["val_summary"]["best_val_metrics"].keys())
        for k in val_keys:
            vals = [r["val_summary"]["best_val_metrics"][k] for r in seed_results]
            agg_val[k] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals, ddof=0)), 5),
                "values": vals,
            }

        if seed_results[0]["test_summary"] is not None:
            test_keys = list(seed_results[0]["test_summary"]["test_metrics"].keys())
            for k in test_keys:
                vals = [r["test_summary"]["test_metrics"][k] for r in seed_results]
                agg_test[k] = {
                    "mean": round(float(np.mean(vals)), 5),
                    "std": round(float(np.std(vals, ddof=0)), 5),
                    "values": vals,
                }

    first_val = seed_results[0]["val_summary"]
    first_test = seed_results[0]["test_summary"]
    token_cov = (
        first_test["infer_sequence_stats"]["mean_token_coverage"]
        if first_test is not None
        else first_val["train_sequence_stats"]["mean_token_coverage"]
    )

    final_report = {
        "task_id": task_id,
        "task_name": cfg.get("task_name", task_id),
        "task_type": first_val["task_type"],
        "primary_metric": first_val["primary_metric"],
        "model_id": model_id,
        "model_family": cfg.get("model_family", "unknown"),
        "is_pretrained": bool(cfg.get("is_pretrained", True)),
        "track": track,
        "features_mode": cfg.get("features_mode", "mean_pooling"),
        "max_seq_len": cfg.get("max_seq_len"),
        "trunc_strategy": cfg.get("trunc_strategy", "head_tail"),
        "mean_token_coverage": token_cov,
        "parameter_counts": first_val["parameter_counts"],
        "locked_hyperparams": best_params,
        "lr_search_history": grid_records,
        "seeds": seeds,
        "val_metrics_agg": agg_val,
        "test_metrics_agg": agg_test,
        "provenance": {
            "train_sha256": first_val["train_sha256"],
            "val_sha256": first_val["val_sha256"],
            "test_sha256": first_test["infer_sha256"] if first_test else "",
        },
        "per_seed": seed_results,
    }
    result_path = os.path.join(track_dir, "benchmark_result.json")
    save_json(final_report, result_path)
    logging.info("Saved strict benchmark summary -> %s", result_path)
    if primary_metric in agg_test:
        m = agg_test[primary_metric]
        logging.info(
            "FINAL TEST [%s | %s | %s] %s = %.4f ± %.4f (coverage=%.1f%%)",
            task_id,
            model_id,
            track,
            primary_metric,
            m["mean"],
            m["std"],
            token_cov * 100.0,
        )
    return final_report


def main() -> None:
    p = argparse.ArgumentParser(description="Strict Dual-Track RNA Benchmark Sweep Runner")
    p.add_argument(
        "--protocol_config",
        type=str,
        default=str(_BENCH_ROOT / "configs" / "protocols" / "dual_track.yaml"),
    )
    p.add_argument("--task_config", type=str, required=True, help="Path to task YAML")
    p.add_argument("--model_config", type=str, required=True, help="Path to model YAML")
    p.add_argument(
        "--tracks",
        type=str,
        nargs="+",
        default=None,
        choices=["frozen_probe", "full_ft"],
        help="Tracks to run (defaults: both tracks for pretrained models, full_ft for scratch baselines)",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Override random seeds (default: 0 1 2)")
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--output_root", type=str, default="outputs/benchmark")
    p.add_argument("--embedding_cache_dir", type=str, default="outputs/.embedding_cache")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--num_epochs", type=int, default=None, help="Optional epoch override (e.g. smoke test)")
    p.add_argument("--disable_tqdm", action="store_true")
    args = p.parse_args()

    cfg: Dict[str, Any] = {}
    for path in (args.protocol_config, args.task_config, args.model_config):
        cfg.update(load_yaml_dict(path))

    cfg["gpu"] = args.gpu
    cfg["embedding_cache_dir"] = args.embedding_cache_dir
    if args.num_epochs is not None:
        cfg["num_epochs"] = args.num_epochs
        if isinstance(cfg.get("tracks"), dict):
            for t_dict in cfg["tracks"].values():
                t_dict["num_epochs"] = args.num_epochs
    if args.disable_tqdm:
        cfg["disable_tqdm"] = True

    cfg = expand_data_root(cfg, args.data_root)
    seeds = args.seeds if args.seeds is not None else cfg.get("seeds", [0, 1, 2])

    if args.tracks is not None:
        tracks = args.tracks
    elif not cfg.get("is_pretrained", True):
        # Non-pretrained baselines (OneHotCNN, KmerMLP, scratch Transformer) only need supervised full_ft
        tracks = ["full_ft"]
    else:
        tracks = ["frozen_probe", "full_ft"]

    for tr in tracks:
        run_strict_track(cfg, track=tr, seeds=seeds, output_root=args.output_root)


if __name__ == "__main__":
    main()
