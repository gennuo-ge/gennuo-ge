#!/usr/bin/env python3
"""Execute the literature-backed Task x Best-Models matrix on a Linux GPU server.

Supports two execution styles:
  1. Single active environment (`--env_group unirna` inside `conda activate unirna`, or
     `--env_group hf_rna` inside `conda activate hf_rna_bench`).
  2. Automatic Cross-Environment Dispatch (`--auto_conda`, optionally `--conda_root /data/han_group/wanghengke/miniforge3`):
     Automatically resolves each model's target conda environment Python binary (`envs/unirna/bin/python`
     vs `envs/hf_rna_bench/bin/python`) so one command from `base` runs the entire multi-model benchmark!
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

_BENCH_ROOT = Path(__file__).resolve().parent.parent


def detect_conda_root(cli_root: str | None) -> Path:
    if cli_root:
        return Path(cli_root).expanduser().resolve()
    default_han = Path("/data/han_group/wanghengke/miniforge3")
    if default_han.exists():
        return default_han
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        return Path(conda_exe).resolve().parent.parent
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        p = Path(prefix).resolve()
        return p.parent.parent if p.parent.name == "envs" else p
    return default_han


def resolve_task_models(
    matrix_cfg: Dict[str, Any],
    task_key: str,
    env_group: str,
    include_general: bool = True,
) -> List[str]:
    t_info = matrix_cfg["tasks"][task_key]
    ordered: List[str] = []
    if include_general:
        ordered.extend(matrix_cfg.get("core_general_models", []))
    ordered.extend(t_info.get("task_best_specialists", []))

    deduped = list(dict.fromkeys(ordered))
    if env_group == "all":
        return deduped

    allowed = set(matrix_cfg["env_groups"][env_group])
    return [m for m in deduped if m in allowed]


def resolve_python_for_model(
    matrix_cfg: Dict[str, Any],
    model_id: str,
    auto_conda: bool,
    conda_root: Path,
) -> str:
    if not auto_conda:
        return sys.executable

    env_map: Dict[str, str] = matrix_cfg.get("conda_env_map", {})
    for group_name, models in matrix_cfg.get("env_groups", {}).items():
        if model_id in models:
            conda_env_name = env_map.get(group_name, group_name)
            py_bin = conda_root / "envs" / conda_env_name / "bin" / "python"
            if not py_bin.exists():
                raise FileNotFoundError(
                    f"Model '{model_id}' requires conda env '{conda_env_name}' at {py_bin}, "
                    f"which does not exist yet. Run `python scripts/check_server_envs.py` for setup."
                )
            return str(py_bin)
    return sys.executable


def main() -> None:
    p = argparse.ArgumentParser(description="Run Literature-Recommended Task x RNA Model Matrix")
    p.add_argument(
        "--matrix_config",
        type=str,
        default=str(_BENCH_ROOT / "configs" / "task_model_matrix.yaml"),
    )
    p.add_argument(
        "--env_group",
        type=str,
        default="all",
        choices=["unirna", "hf_rna", "rnafm_native", "all"],
        help="Filter models belonging to a specific env group, or 'all' (use with --auto_conda)",
    )
    p.add_argument(
        "--auto_conda",
        action="store_true",
        help="Automatically dispatch each model to its corresponding conda env python binary",
    )
    p.add_argument(
        "--conda_root",
        type=str,
        default=None,
        help="Miniforge/Conda root (auto-detects /data/han_group/wanghengke/miniforge3)",
    )
    p.add_argument(
        "--phase",
        type=str,
        default="1A",
        choices=["1A", "1B", "all"],
    )
    p.add_argument(
        "--tasks",
        type=str,
        nargs="*",
        default=None,
        help="Specific task keys, e.g. T06 T01 T02",
    )
    p.add_argument("--tracks", type=str, nargs="+", default=None, choices=["frozen_probe", "full_ft"])
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--output_root", type=str, default="outputs/benchmark")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--list", action="store_true", help="Print the Task x Best-Models plan and exit")
    args = p.parse_args()

    with open(args.matrix_config, "r", encoding="utf-8") as f:
        matrix_cfg: Dict[str, Any] = yaml.safe_load(f)

    conda_root = detect_conda_root(args.conda_root)
    tasks_dict: Dict[str, Any] = matrix_cfg["tasks"]
    selected_tasks = (
        args.tasks
        if args.tasks
        else [
            tk
            for tk, tv in tasks_dict.items()
            if args.phase == "all" or str(tv.get("phase")) == args.phase
        ]
    )

    if args.list:
        print(f"=== Recommended Foundational RNA Benchmark Plan (env_group={args.env_group}) ===")
        for tk in selected_tasks:
            tv = tasks_dict[tk]
            models = resolve_task_models(matrix_cfg, tk, args.env_group)
            print(f"  {tk} [{tv['phase']}] {tv['category']}")
            print(f"      config: {tv['config']}")
            print(f"      models ({len(models)}): {', '.join(models)}")
        return

    last_py = sys.executable
    for tk in selected_tasks:
        if tk not in tasks_dict:
            raise KeyError(f"Unknown task key '{tk}'. Valid keys: {list(tasks_dict.keys())}")
        task_yaml = _BENCH_ROOT / tasks_dict[tk]["config"]
        models = resolve_task_models(matrix_cfg, tk, args.env_group)
        for model_id in models:
            py_exec = resolve_python_for_model(matrix_cfg, model_id, args.auto_conda, conda_root)
            last_py = py_exec
            model_yaml = _BENCH_ROOT / "configs" / "models" / f"{model_id}.yaml"
            cmd = [
                py_exec,
                str(_BENCH_ROOT / "scripts" / "run_sweep.py"),
                "--task_config",
                str(task_yaml),
                "--model_config",
                str(model_yaml),
                "--output_root",
                args.output_root,
                "--gpu",
                str(args.gpu),
            ]
            if args.data_root:
                cmd.extend(["--data_root", args.data_root])
            if args.tracks:
                cmd.extend(["--tracks", *args.tracks])
            if args.seeds:
                cmd.extend(["--seeds", *[str(s) for s in args.seeds]])

            print("\n" + "=" * 76)
            print(f"[MATRIX] Task={tk} | Model={model_id} | Python={py_exec}")
            print("=" * 76)
            subprocess.run(cmd, check=True)

    subprocess.run(
        [
            last_py,
            str(_BENCH_ROOT / "scripts" / "aggregate_results.py"),
            "--output_root",
            args.output_root,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
