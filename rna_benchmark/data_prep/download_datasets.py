#!/usr/bin/env python3
"""Download Phase 1 benchmark datasets and record SHA-256 provenance manifests."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict

import yaml

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from src.utils import compute_sha256, save_json  # noqa: E402


def _looks_like_html_error(file_path: Path) -> bool:
    with open(file_path, "rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def download_file(url: str, dest: Path, overwrite: bool = False) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        print(f"[SKIP] {dest} already exists.")
        return compute_sha256(dest)

    print(f"[GET]  {url}\n    -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (RNA-Benchmark/0.1)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)

    if _looks_like_html_error(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Received an HTML page instead of data for {url} (likely Google Drive quota check). "
            f"Install `pip install gdown` and run `gdown --fuzzy '{url}' -O '{dest}'`."
        )

    tmp.replace(dest)
    return compute_sha256(dest)


def main() -> None:
    p = argparse.ArgumentParser(description="Download RNA Benchmark Datasets")
    p.add_argument(
        "--catalog",
        type=str,
        default=str(_BENCH_ROOT / "data_prep" / "datasets_catalog.yaml"),
    )
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument(
        "--datasets",
        type=str,
        nargs="*",
        default=None,
        help="Specific dataset keys (e.g. beacon_crispr_on beacon_mrl), or omit to use --phase",
    )
    p.add_argument("--phase", type=str, default="1A", choices=["1A", "1B", "all"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--list", action="store_true", help="List available datasets and exit")
    args = p.parse_args()

    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog: Dict[str, Any] = yaml.safe_load(f)["datasets"]

    if args.list:
        for key, meta in catalog.items():
            print(f"{key:22s} [Phase {meta['phase']}] — {meta['description']}")
        return

    selected = (
        args.datasets
        if args.datasets
        else [
            k
            for k, m in catalog.items()
            if args.phase == "all" or str(m.get("phase")) == args.phase
        ]
    )

    manifest: Dict[str, Any] = {}
    data_root = Path(args.data_root)
    for key in selected:
        if key not in catalog:
            raise KeyError(f"Unknown dataset key '{key}'. Run with --list to inspect available keys.")
        meta = catalog[key]
        manifest[key] = {"phase": meta["phase"], "files": {}}
        for fname, url in meta["files"].items():
            dest = data_root / key / fname
            sha = download_file(url, dest, overwrite=args.overwrite)
            manifest[key]["files"][fname] = {
                "path": str(dest),
                "sha256": sha,
                "size_bytes": dest.stat().st_size,
            }

    manifest_path = _BENCH_ROOT / "data_prep" / "manifests" / "download_manifest.json"
    save_json(manifest, manifest_path)
    print(f"Saved SHA-256 download manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
