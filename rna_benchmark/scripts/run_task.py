#!/usr/bin/env python3
"""Single-run CLI entry point (supports modular task+model YAML or legacy property YAML)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import yaml

# Add rna_benchmark root to sys.path so `src.*` imports work without installation
_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from src.engine import evaluate_on_test, train_and_validate  # noqa: E402
from src.utils import save_json, setup_logging  # noqa: E402


def load_yaml_dict(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strict Multi-Model RNA Benchmark — Single Run")
    # Modular config composition
    p.add_argument("--protocol_config", type=str, default=None, help="Protocol YAML (optional)")
    p.add_argument("--task_config", type=str, default=None, help="Task YAML (configs/tasks/*.yaml)")
    p.add_argument("--model_config", type=str, default=None, help="Model YAML (configs/models/*.yaml)")
    p.add_argument("--config", type=str, default=None, help="Standalone/legacy YAML config")

    # Execution & mode
    p.add_argument("--mode", type=str, default=None, choices=["train", "post_train", "infer"])
    p.add_argument("--track", type=str, default=None, choices=["frozen_probe", "full_ft"])
    p.add_argument("--eval_test", action="store_true", help="Evaluate best val checkpoint once on test after train")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)

    # Dataset overrides
    p.add_argument("--data_root", type=str, default=None, help="Root directory replacing ${DATA_ROOT} in task configs")
    p.add_argument("--train_csv_path", type=str, default=None)
    p.add_argument("--val_csv_path", type=str, default=None)
    p.add_argument("--infer_csv_path", type=str, default=None)
    p.add_argument("--max_seq_len", type=int, default=None)
    p.add_argument("--trunc_strategy", type=str, default=None, choices=["head_tail", "head", "tail", "none"])

    # Model & optimization overrides
    p.add_argument("--encoder_type", type=str, default=None)
    p.add_argument("--base_model_path", type=str, default=None)
    p.add_argument("--saved_model_path", type=str, default=None)
    p.add_argument("--features_mode", type=str, default=None)
    p.add_argument("--head_arch", type=str, default=None, choices=["linear", "mlp"])
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--base_lr", type=float, default=None)
    p.add_argument("--head_lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--amp_dtype", type=str, default=None, choices=["none", "fp16", "bf16"])
    p.add_argument("--disable_tqdm", action="store_true")
    return p


def expand_data_root(cfg: Dict[str, Any], cli_data_root: str | None = None) -> Dict[str, Any]:
    data_root = cli_data_root or cfg.get("data_root") or os.environ.get("RNA_BENCH_DATA_ROOT", "data")
    out = dict(cfg)
    for key in ("train_csv_path", "val_csv_path", "infer_csv_path"):
        val = out.get(key)
        if isinstance(val, str) and "${DATA_ROOT}" in val:
            out[key] = val.replace("${DATA_ROOT}", str(data_root))
    return out


def merge_configs(args: argparse.Namespace) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "mode": "train",
        "track": "full_ft",
        "gpu": 0,
        "seed": 0,
        "features_mode": "mean_pooling",
        "head_arch": "linear",
        "num_epochs": 30,
        "batch_size": 64,
        "base_lr": 3e-5,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "patience": 5,
        "trunc_strategy": "head_tail",
        "amp_dtype": "none",
    }

    # Precedence: defaults < protocol < task < model < standalone config < CLI flags
    for path in (args.protocol_config, args.task_config, args.model_config, args.config):
        cfg.update(load_yaml_dict(path))

    # Apply track-specific protocol overrides if present
    active_track = args.track or cfg.get("track", "full_ft")
    tracks_block = cfg.get("tracks", {})
    if isinstance(tracks_block, dict) and active_track in tracks_block:
        for k, v in tracks_block[active_track].items():
            # Do not overwrite model-specific batch_size or max_seq_len if set in model_config
            if k not in ("lr_grid",):
                cfg.setdefault(k, v)
                if k in ("freeze_backbone", "cache_embeddings", "head_arch", "patience", "num_epochs"):
                    cfg[k] = v

    for key, val in vars(args).items():
        if key in ("protocol_config", "task_config", "model_config", "config", "eval_test", "disable_tqdm"):
            continue
        if val is not None:
            cfg[key] = val
    if args.disable_tqdm:
        cfg["disable_tqdm"] = True

    cfg = expand_data_root(cfg, args.data_root)
    if not cfg.get("output_dir"):
        task_id = cfg.get("task_id", "custom_task")
        model_id = cfg.get("model_id") or cfg.get("encoder_type", "model")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cfg["output_dir"] = f"outputs/{task_id}/{model_id}/{cfg['track']}/seed_{cfg['seed']}_{stamp}"

    return cfg


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = merge_configs(args)

    setup_logging(cfg["output_dir"], log_name=cfg["mode"])
    save_json(cfg, os.path.join(cfg["output_dir"], "resolved_config.json"))
    logging.info("Resolved run configuration: %s", cfg)

    if cfg["mode"] in ("train", "post_train"):
        val_summary = train_and_validate(cfg)
        if args.eval_test and cfg.get("infer_csv_path"):
            evaluate_on_test(cfg, checkpoint_path=val_summary["best_ckpt_path"])
    elif cfg["mode"] == "infer":
        evaluate_on_test(cfg, checkpoint_path=cfg.get("saved_model_path"))
    else:
        raise ValueError(f"Unsupported mode: {cfg['mode']}")


if __name__ == "__main__":
    main()
