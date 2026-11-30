#!/usr/bin/env python3
"""Pre-download Hugging Face RNA foundation model checkpoints into a portable `hf_cache` directory.

Supports two workflows when `github.com` / `huggingface.co` is restricted on the GPU server:
  1. Server via domestic mirror (if `hf-mirror.com` is reachable on the server):
       HF_ENDPOINT=https://hf-mirror.com python scripts/precache_hf_models.py \
         --cache_dir /data/han_group/wanghengke/hf_cache
  2. Local Windows PC -> WinSCP upload (if the server has zero external internet):
       python scripts/precache_hf_models.py --cache_dir D:\\编程\\大模型调研\\hf_cache
     Then upload `hf_cache` to `/data/han_group/wanghengke/hf_cache` via WinSCP and export on server:
       export HF_HOME=/data/han_group/wanghengke/hf_cache
       export HF_HUB_OFFLINE=1
       export TRANSFORMERS_OFFLINE=1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List


RECOMMENDED_HF_REPOS: List[str] = [
    # Core general RNA foundation models (BEACON / RnaBench / mRNABench)
    "multimolecule/rnafm",
    "multimolecule/rinalmo-giga",
    "multimolecule/rinalmo-mega",
    "multimolecule/rnaernie",
    "multimolecule/ernierna",
    "multimolecule/rnamsm",
    "multimolecule/rnabert",
    # Top task/region specialists
    "multimolecule/utrlm-mrl",
    "multimolecule/utrlm-te_el",
    "multimolecule/utrbert-6mer",
    "multimolecule/splicebert",
    "multimolecule/splicebert-human.510",
    "multimolecule/mrnafm",
    "quietflamingo/orthrus-base-4-track",
    "lhallee/CodonBERT",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-cache Hugging Face RNA models for server/offline use")
    p.add_argument(
        "--cache_dir",
        type=str,
        required=True,
        help="Target HF_HOME directory (e.g. /data/han_group/wanghengke/hf_cache or D:\\hf_cache)",
    )
    p.add_argument(
        "--models",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of HF repo IDs (defaults to all 15 recommended RNA models)",
    )
    p.add_argument(
        "--hf_endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional mirror endpoint, e.g. https://hf-mirror.com",
    )
    p.add_argument("--list", action="store_true", help="List all 15 HF repo IDs and exit")
    args = p.parse_args()

    if args.list:
        for repo in RECOMMENDED_HF_REPOS:
            print(repo)
        return

    cache_root = Path(args.cache_dir).expanduser().resolve()
    hub_dir = cache_root / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.rstrip("/")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Please install `huggingface_hub` first: `pip install huggingface_hub`") from exc

    repos = args.models if args.models else RECOMMENDED_HF_REPOS
    for idx, repo_id in enumerate(repos, start=1):
        print(f"[{idx}/{len(repos)}] Caching {repo_id} -> {hub_dir}")
        snapshot_download(repo_id=repo_id, cache_dir=str(hub_dir), resume_download=True)

    print(
        f"\n[OK] Cached {len(repos)} models into {cache_root}.\n"
        f"On the Linux server, export:\n"
        f"  export HF_HOME={cache_root}\n"
        f"  export HF_HUB_OFFLINE=1\n"
        f"  export TRANSFORMERS_OFFLINE=1"
    )


if __name__ == "__main__":
    main()
