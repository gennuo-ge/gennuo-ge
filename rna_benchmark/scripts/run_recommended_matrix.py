#!/usr/bin/env python3
"""Execute the literature-backed Task x Best-Models matrix on a Linux GPU server.

Automatically filters models by `--env_group` (`unirna` vs `hf_rna`) so you can run all
Uni-RNA + baseline jobs in `unirna_bench` and all BEACON/mRNABench/RnaBench models in
`hf_rna_bench` without environment dependency clashes, then aggregates the leaderboard.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

_BENCH_ROOT = Path(__file__).resolve().parent.parent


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

    # Deduplicate while preserving order
    deduped = list(dict.fromkeys(ordered))
    if env_group == "all":
        return deduped

    allowed = set(matrix_cfg["env_groups"][env_group])
    return [m for m in deduped if m in allowed]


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
        required=False,
        default="all",
        choices=["unirna", "hf_rna", "all"],
        help="Filter models belonging to the active conda environment (`unirna` or `hf_rna`)",
    )
    p.add_argument(
        "--phase",
        type=str,
        default="1A",
        choices=["1A", "1B", "all"],
        help="Which phase tasks to run when --tasks is omitted (default: 1A)",
    )
    p.add_argument(
        "--tasks",
        type=str,
        nargs="*",
        default=None,
        help="Specific task keys, e.g. T06 T01 T02 (omit to run all tasks in --phase)",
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

    for tk in selected_tasks:
        if tk not in tasks_dict:
            raise KeyError(f"Unknown task key '{tk}'. Valid keys: {list(tasks_dict.keys())}")
        task_yaml = _BENCH_ROOT / tasks_dict[tk]["config"]
        models = resolve_task_models(matrix_cfg, tk, args.env_group)
        for model_id in models:
            model_yaml = _BENCH_ROOT / "configs" / "models" / f"{model_id}.yaml"
            cmd = [
                sys.executable,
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
            print(f"[MATRIX] Task={tk} | Model={model_id} | EnvGroup={args.env_group}")
            print("=" * 76)
            subprocess.run(cmd, check=True)

    subprocess.run(
        [
            sys.executable,
            str(_BENCH_ROOT / "scripts" / "aggregate_results.py"),
            "--output_root",
            args.output_root,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
