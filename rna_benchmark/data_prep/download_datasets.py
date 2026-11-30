#!/usr/bin/env python3
"""Server-ready RNA benchmark dataset downloader aligned with `RNA下游任务与Benchmark.xlsx`.

Features tailored for headless Linux GPU servers (including campus/lab intranets):
  1. Uses the exact primary URLs from `RNA下游任务与Benchmark.xlsx` by default.
  2. Automatic failover to byte-identical MD5-verified Hugging Face mirrors (`hf_mirror_url`)
     whenever `drive.usercontent.google.com` times out or returns a quota HTML page.
  3. Supports `--prefer_hf_mirror` + `--hf_endpoint https://hf-mirror.com` (or `HF_ENDPOINT` env)
     for servers in mainland China where Google Drive is blocked.
  4. Supports `--gh_proxy` (e.g., `https://ghfast.top/`) for `raw.githubusercontent.com` URLs.
  5. Verifies MD5 (against official BEACON manifests) and records SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from src.utils import compute_sha256, save_json  # noqa: E402


def compute_md5(file_path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _looks_like_html_error(file_path: Path) -> bool:
    with open(file_path, "rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def _rewrite_url_for_mirrors(
    url: str,
    hf_endpoint: Optional[str] = None,
    gh_proxy: Optional[str] = None,
) -> str:
    if hf_endpoint and url.startswith("https://huggingface.co/"):
        base = hf_endpoint.rstrip("/")
        return base + url[len("https://huggingface.co") :]
    if gh_proxy and url.startswith("https://raw.githubusercontent.com/"):
        prefix = gh_proxy.rstrip("/") + "/"
        return prefix + url
    return url


DEFAULT_GH_PROXIES = [
    "https://ghfast.top",
    "https://gh-proxy.com",
]


def _candidate_urls(
    entry: str | Dict[str, Any],
    prefer_hf_mirror: bool = False,
    hf_endpoint: Optional[str] = None,
    gh_proxy: Optional[str] = None,
) -> tuple[List[str], Optional[str]]:
    if isinstance(entry, str):
        entry = {"url": entry}

    primary: str = entry["url"]
    hf_mirror: Optional[str] = entry.get("hf_mirror_url")
    expected_md5: Optional[str] = entry.get("md5")

    raw_list = [hf_mirror, primary] if (prefer_hf_mirror and hf_mirror) else [primary, hf_mirror]
    urls: List[str] = []

    for u in raw_list:
        if not u:
            continue
        rewritten = _rewrite_url_for_mirrors(u, hf_endpoint=hf_endpoint, gh_proxy=gh_proxy)
        if rewritten not in urls:
            urls.append(rewritten)

        # Automatic domestic mirror fallbacks when direct huggingface.co / githubusercontent time out
        if u.startswith("https://huggingface.co/"):
            auto_hf = "https://hf-mirror.com" + u[len("https://huggingface.co") :]
            if auto_hf not in urls:
                if prefer_hf_mirror and not hf_endpoint:
                    urls.insert(0, auto_hf)
                else:
                    urls.append(auto_hf)

        if u.startswith("https://raw.githubusercontent.com/"):
            for proxy in DEFAULT_GH_PROXIES:
                proxied = f"{proxy.rstrip('/')}/{u}"
                if proxied not in urls:
                    if prefer_hf_mirror and not gh_proxy:
                        urls.insert(0, proxied)
                    else:
                        urls.append(proxied)

    return urls, expected_md5


def download_with_fallback(
    urls: List[str],
    dest: Path,
    expected_md5: Optional[str] = None,
    overwrite: bool = False,
    timeout: int = 60,
    retries_per_url: int = 2,
) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        actual_md5 = compute_md5(dest)
        if expected_md5 is None or actual_md5 == expected_md5:
            print(f"[SKIP] {dest} already exists and passed verification.")
            return {
                "path": str(dest),
                "source_url": "cached_on_disk",
                "md5": actual_md5,
                "sha256": compute_sha256(dest),
                "size_bytes": dest.stat().st_size,
            }
        print(f"[WARN] Existing file {dest} MD5 mismatch ({actual_md5} != {expected_md5}); re-downloading.")

    errors: List[str] = []
    tmp = dest.with_suffix(dest.suffix + ".part")

    for url in urls:
        for attempt in range(1, retries_per_url + 1):
            try:
                print(f"[GET]  ({attempt}/{retries_per_url}) {url}\n    -> {dest}")
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0 (RNA-Benchmark-Server/0.2)"}
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)

                if _looks_like_html_error(tmp):
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("Received HTML quota/login page instead of raw dataset file.")

                actual_md5 = compute_md5(tmp)
                if expected_md5 and actual_md5 != expected_md5:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"MD5 mismatch: got {actual_md5}, expected {expected_md5}."
                    )

                tmp.replace(dest)
                sha = compute_sha256(dest)
                print(f"[OK]   Saved {dest} ({dest.stat().st_size:,} bytes, md5={actual_md5})")
                return {
                    "path": str(dest),
                    "source_url": url,
                    "md5": actual_md5,
                    "sha256": sha,
                    "size_bytes": dest.stat().st_size,
                }
            except Exception as exc:  # noqa: BLE001
                tmp.unlink(missing_ok=True)
                msg = f"{url} (attempt {attempt}): {exc}"
                print(f"[FAIL] {msg}")
                errors.append(msg)
                time.sleep(1.5)

    raise RuntimeError(
        f"All download URLs failed for {dest.name}:\n  - " + "\n  - ".join(errors)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Server-Side RNA Benchmark Dataset Downloader")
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
        help="Specific dataset keys (e.g. beacon_crispr_on beacon_mrl), or omit to filter by --phase",
    )
    p.add_argument(
        "--phase",
        type=str,
        default="1A",
        choices=["1A", "1B", "1.5", "2", "all"],
        help="Phase group to download when --datasets is omitted (default: 1A)",
    )
    p.add_argument(
        "--prefer_hf_mirror",
        action="store_true",
        help="Try MD5-verified Hugging Face mirror before Google Drive (recommended on mainland servers)",
    )
    p.add_argument(
        "--hf_endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional Hugging Face mirror endpoint, e.g. https://hf-mirror.com",
    )
    p.add_argument(
        "--gh_proxy",
        type=str,
        default=os.environ.get("GH_PROXY"),
        help="Optional GitHub raw proxy prefix, e.g. https://ghfast.top",
    )
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--list", action="store_true", help="List all 23 Excel-aligned datasets and exit")
    args = p.parse_args()

    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog: Dict[str, Any] = yaml.safe_load(f)["datasets"]

    if args.list:
        for key, meta in catalog.items():
            excel_id = meta.get("excel_id", "")
            print(f"{key:24s} [{excel_id:13s} | Phase {str(meta['phase']):3s}] — {meta['description']}")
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
            raise KeyError(f"Unknown dataset key '{key}'. Run with `--list` to inspect available keys.")
        meta = catalog[key]
        manifest[key] = {
            "excel_id": meta.get("excel_id", ""),
            "phase": str(meta["phase"]),
            "files": {},
        }
        for fname, entry in meta["files"].items():
            urls, expected_md5 = _candidate_urls(
                entry,
                prefer_hf_mirror=args.prefer_hf_mirror,
                hf_endpoint=args.hf_endpoint,
                gh_proxy=args.gh_proxy,
            )
            dest = data_root / key / fname
            manifest[key]["files"][fname] = download_with_fallback(
                urls=urls,
                dest=dest,
                expected_md5=expected_md5,
                overwrite=args.overwrite,
                timeout=args.timeout,
            )

    manifest_path = _BENCH_ROOT / "data_prep" / "manifests" / "download_manifest.json"
    save_json(manifest, manifest_path)
    print(f"\nAll requested datasets verified! Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    main()
