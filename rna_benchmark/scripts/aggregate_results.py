#!/usr/bin/env python3
"""Aggregate `benchmark_result.json` files into publication-ready CSV & Markdown leaderboards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def collect_results(output_root: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for res_file in sorted(output_root.rglob("benchmark_result.json")):
        with open(res_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        primary = data["primary_metric"]
        val_agg = data.get("val_metrics_agg", {}).get(primary, {})
        test_agg = data.get("test_metrics_agg", {}).get(primary, {})

        row: Dict[str, Any] = {
            "task_id": data["task_id"],
            "task_name": data.get("task_name", data["task_id"]),
            "track": data["track"],
            "model_id": data["model_id"],
            "model_family": data.get("model_family", ""),
            "is_pretrained": data.get("is_pretrained", True),
            "primary_metric": primary,
            "test_mean": test_agg.get("mean"),
            "test_std": test_agg.get("std"),
            "test_formatted": (
                f"{test_agg['mean']:.4f} ± {test_agg['std']:.4f}"
                if "mean" in test_agg
                else "N/A"
            ),
            "val_mean": val_agg.get("mean"),
            "val_std": val_agg.get("std"),
            "token_coverage_pct": round(float(data.get("mean_token_coverage", 1.0)) * 100.0, 1),
            "trainable_params": data.get("parameter_counts", {}).get("trainable_params"),
            "total_params": data.get("parameter_counts", {}).get("total_params"),
            "locked_lr": json.dumps(data.get("locked_hyperparams", {})),
            "num_seeds": len(data.get("seeds", [])),
        }
        records.append(row)
    return records


def render_markdown_tables(df: pd.DataFrame) -> str:
    lines = ["# RNA Foundation Model Benchmark Leaderboard\n"]
    if df.empty:
        lines.append("_No benchmark_result.json files found._\n")
        return "\n".join(lines)

    for (task_id, task_name), task_df in df.groupby(["task_id", "task_name"], sort=True):
        metric = task_df["primary_metric"].iloc[0]
        lines.append(f"## {task_id}: {task_name} (Primary Metric: `{metric}`)\n")
        sub = task_df.sort_values(
            by=["track", "test_mean"], ascending=[True, False]
        )[
            [
                "track",
                "model_id",
                "model_family",
                "test_formatted",
                "token_coverage_pct",
                "trainable_params",
                "num_seeds",
            ]
        ]
        headers = [
            "Track",
            "Model",
            "Family",
            f"Test {metric} (mean ± std)",
            "Coverage (%)",
            "Trainable Params",
            "Seeds",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['track']}` | **{r['model_id']}** | {r['model_family']} | "
                f"{r['test_formatted']} | {r['token_coverage_pct']}% | "
                f"{r['trainable_params']:,} | {r['num_seeds']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate RNA Benchmark Results into Leaderboard")
    p.add_argument("--output_root", type=str, default="outputs/benchmark")
    p.add_argument("--out_csv", type=str, default="outputs/benchmark/leaderboard.csv")
    p.add_argument("--out_md", type=str, default="outputs/benchmark/leaderboard.md")
    args = p.parse_args()

    records = collect_results(Path(args.output_root))
    df = pd.DataFrame(records)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    md_text = render_markdown_tables(df)
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved CSV -> {args.out_csv}\nSaved Markdown -> {args.out_md}")


if __name__ == "__main__":
    main()
