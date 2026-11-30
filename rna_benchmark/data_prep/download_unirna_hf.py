#!/usr/bin/env python3
"""Server-side downloader for `pkugrc/Uni-RNA` on Hugging Face (pretrained weights + Uni-RNA data).

Important upstream notes verified directly against `https://huggingface.co/pkugrc/Uni-RNA`:
  1. `pkugrc/Uni-RNA` is a GATED Hugging Face model repository:
     - First visit https://huggingface.co/pkugrc/Uni-RNA in your browser once to accept the license.
     - Export `HF_TOKEN=hf_xxx` on your Linux GPU server (or pass `--hf_token`).
     - If your server cannot reach huggingface.co directly, set `--hf_endpoint https://hf-mirror.com`.
  2. Upstream README path correction:
     - Uni-RNA's GitHub README mentions `resource/pretrain-weights/weights`, but the actual repo
       root on Hugging Face has NO `resource/` prefix! The real paths are:
         * `pretrain-weights/weights/unirna_L8/*`
         * `pretrain-weights/weights/unirna_L12/*`
         * `pretrain-weights/weights/unirna_L16/*`
         * `data/*` (17 Uni-RNA organized test/holdout datasets)
         * `weights/*` (Uni-RNA finetuned task checkpoints)
  3. Scope of `pkugrc/Uni-RNA/data/*`:
     - Uni-RNA's HF repo provides `test.csv` / `holdout.csv` / `test.pkl` for reproducing Uni-RNA's
       paper inference, NOT `train.csv` + `val.csv`. For multi-model training & probing (Track A/B),
       also run `python data_prep/download_datasets.py` to pull full train/val/test splits.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List


REPO_ID = "pkugrc/Uni-RNA"


def build_allow_patterns(what: str, model_scales: List[str]) -> List[str]:
    patterns: List[str] = ["README.md", "License"]
    if what in ("pretrain", "weights_and_data", "all"):
        for scale in model_scales:
            patterns.append(f"pretrain-weights/weights/unirna_{scale}/*")
    if what in ("data", "weights_and_data", "all"):
        patterns.append("data/**")
    if what in ("finetuned_ckpt", "all"):
        patterns.append("weights/**")
    return patterns


def main() -> None:
    p = argparse.ArgumentParser(description="Download Uni-RNA weights & data onto Linux server")
    p.add_argument(
        "--local_dir",
        type=str,
        default="weights/pkugrc_Uni-RNA",
        help="Target directory on the server",
    )
    p.add_argument(
        "--what",
        type=str,
        default="weights_and_data",
        choices=["pretrain", "data", "weights_and_data", "finetuned_ckpt", "all"],
        help=(
            "'pretrain': only unirna_L{8,12,16} (~1 GB); "
            "'data': only Uni-RNA organized test sets (~3.4 GB); "
            "'weights_and_data' (default): both pretrain weights and data; "
            "'all': also includes 20+ GB of downstream finetuned checkpoints."
        ),
    )
    p.add_argument(
        "--scales",
        type=str,
        nargs="+",
        default=["L8", "L12", "L16"],
        choices=["L8", "L12", "L16"],
        help="Which Uni-RNA pretrained scales to download",
    )
    p.add_argument(
        "--hf_token",
        type=str,
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="Hugging Face access token (required because pkugrc/Uni-RNA is gated)",
    )
    p.add_argument(
        "--hf_endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional mirror endpoint for mainland servers, e.g. https://hf-mirror.com",
    )
    args = p.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.rstrip("/")

    if not args.hf_token:
        raise SystemExit(
            "[ERROR] `pkugrc/Uni-RNA` on Hugging Face is a gated repository.\n"
            "1. Accept the access prompt once at https://huggingface.co/pkugrc/Uni-RNA\n"
            "2. Create a Read token at https://huggingface.co/settings/tokens\n"
            "3. Re-run with `HF_TOKEN=hf_xxx python data_prep/download_unirna_hf.py ...`"
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "Please install `huggingface_hub` first: `pip install -U huggingface_hub`"
        ) from exc

    allow_patterns = build_allow_patterns(args.what, args.scales)
    out_dir = Path(args.local_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Downloading from {REPO_ID} -> {out_dir}")
    print(f"[INFO] Endpoint: {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
    print(f"[INFO] Patterns: {allow_patterns}")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
        token=args.hf_token,
        resume_download=True,
    )

    # Create convenient symlinks under `weights/unirna_L{8,12,16}` so default model configs work out of the box
    weights_link_root = Path("weights").resolve()
    weights_link_root.mkdir(parents=True, exist_ok=True)
    for scale in args.scales:
        src_dir = out_dir / "pretrain-weights" / "weights" / f"unirna_{scale}"
        dst_link = weights_link_root / f"unirna_{scale}"
        if src_dir.exists() and not dst_link.exists():
            dst_link.symlink_to(src_dir)
            print(f"[LINK] {dst_link} -> {src_dir}")

    print("\n[OK] Uni-RNA server download complete!")
    print(f"     Pretrain weights dir: {out_dir / 'pretrain-weights' / 'weights'}")
    if args.what in ("data", "weights_and_data", "all"):
        print(f"     Uni-RNA organized test data dir: {out_dir / 'data'}")


if __name__ == "__main__":
    main()
