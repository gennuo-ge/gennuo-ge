#!/usr/bin/env python3
"""Inspect server conda environments, existing Uni-RNA weights, and mirror connectivity.

Run this immediately after uploading `rna_benchmark` to `/data/han_group/wanghengke` via WinSCP:
    python scripts/check_server_envs.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List


PROBE_SNIPPET = """
import json, sys
info = {"python": sys.version.split()[0], "packages": {}, "cuda_available": False, "gpu_count": 0}
for pkg in ["torch", "transformers", "unirna_tf", "fm", "multimolecule", "sklearn", "scipy", "pandas", "pyarrow", "yaml", "tqdm", "mamba_ssm"]:
    try:
        m = __import__(pkg)
        info["packages"][pkg] = getattr(m, "__version__", "installed")
        if pkg == "torch":
            info["cuda_available"] = bool(m.cuda.is_available())
            info["gpu_count"] = int(m.cuda.device_count()) if info["cuda_available"] else 0
    except Exception:
        info["packages"][pkg] = None
print(json.dumps(info))
"""

REQUIRED_BENCH_DEPS = ["torch", "sklearn", "scipy", "pandas", "pyarrow", "yaml", "tqdm"]

NETWORK_PROBES = [
    ("Tsinghua PyPI (pip 国内源)", "https://pypi.tuna.tsinghua.edu.cn/simple/"),
    ("HF-Mirror (模型与BEACON数据国内源)", "https://hf-mirror.com/"),
    ("GitHub Proxy (ghfast.top)", "https://ghfast.top/"),
    ("Zenodo (Allocator 数据源)", "https://zenodo.org/"),
    ("HuggingFace Official", "https://huggingface.co/"),
    ("GitHub Official", "https://github.com/"),
]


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


def probe_env(py_bin: Path) -> Dict[str, object] | None:
    if not py_bin.exists():
        return None
    try:
        res = subprocess.run(
            [str(py_bin), "-c", PROBE_SNIPPET],
            capture_output=True,
            text=True,
            timeout=25,
            check=True,
        )
        return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def probe_url(url: str, timeout: float = 4.0) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except Exception:  # noqa: BLE001
        return False


def find_existing_unirna_weights(search_root: Path) -> List[Path]:
    if not search_root.exists():
        return []
    found: List[Path] = []
    for sub in ("unirna_L16", "unirna_L12", "unirna_L8"):
        try:
            for p in search_root.glob(f"*/**/{sub}"):
                if (p / "config.json").exists():
                    found.append(p)
        except Exception:  # noqa: BLE001
            pass
    return found


def main() -> None:
    p = argparse.ArgumentParser(description="Check server conda environments & network mirrors")
    p.add_argument("--conda_root", type=str, default=None)
    p.add_argument(
        "--envs",
        type=str,
        nargs="*",
        default=["unirna", "hf_rna_bench", "rnafm", "cdsbert", "ERBR-RNA"],
    )
    p.add_argument("--skip_net", action="store_true", help="Skip outbound mirror connectivity check")
    args = p.parse_args()

    conda_root = detect_conda_root(args.conda_root)
    print(f"=== 1. Conda Environments ({conda_root}) ===\n")

    for env_name in args.envs:
        py_bin = conda_root / "envs" / env_name / "bin" / "python"
        info = probe_env(py_bin)
        if info is None:
            print(f"[{env_name:14s}] NOT FOUND ({py_bin})")
            if env_name == "hf_rna_bench":
                print(
                    "   -> Create with Tsinghua mirror (no GitHub access needed):\n"
                    "      conda create -n hf_rna_bench python=3.11 -y\n"
                    f"      {conda_root}/envs/hf_rna_bench/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "
                    "torch -r requirements.txt multimolecule huggingface_hub\n"
                )
            continue

        if "error" in info:
            print(f"[{env_name:14s}] ERROR probing {py_bin}: {info['error']}\n")
            continue

        pkgs: Dict[str, str | None] = info["packages"]  # type: ignore[assignment]
        missing_core = [k for k in REQUIRED_BENCH_DEPS if not pkgs.get(k)]
        capabilities: List[str] = []
        if pkgs.get("unirna_tf"):
            capabilities.append("Uni-RNA (unirna_tf)")
        if pkgs.get("multimolecule"):
            capabilities.append("MultiMolecule (12+ RNA FMs)")
        if pkgs.get("fm"):
            capabilities.append("Native RNA-FM (fm)")
        if pkgs.get("transformers"):
            capabilities.append(f"transformers={pkgs['transformers']}")

        print(
            f"[{env_name:14s}] Python {info['python']} | torch={pkgs.get('torch')} "
            f"| CUDA={info['cuda_available']} (GPUs={info['gpu_count']})"
        )
        print(f"   Capabilities : {', '.join(capabilities) if capabilities else 'basic python'}")
        if missing_core:
            pip_names = [
                "scikit-learn" if m == "sklearn" else ("PyYAML" if m == "yaml" else m)
                for m in missing_core
            ]
            print(
                f"   Missing deps : {missing_core}\n"
                f"   Quick fix    : {conda_root}/envs/{env_name}/bin/pip install "
                f"-i https://pypi.tuna.tsinghua.edu.cn/simple {' '.join(pip_names)}"
            )
        else:
            print("   Benchmark Core: READY")
        print()

    workspace_root = conda_root.parent
    existing_weights = find_existing_unirna_weights(workspace_root)
    if existing_weights:
        print(f"=== 2. Detected Existing Uni-RNA Weights under {workspace_root} ===")
        for w in existing_weights[:6]:
            print(f"   Found: {w}")
        print()

    if not args.skip_net:
        print("=== 3. Outbound Mirror Connectivity Probe (4s timeout each) ===")
        net_ok: Dict[str, bool] = {}
        for label, url in NETWORK_PROBES:
            ok = probe_url(url)
            net_ok[url] = ok
            status = "REACHABLE" if ok else "BLOCKED / TIMEOUT"
            print(f"   {label:38s}: {status}")
        print()
        if net_ok.get("https://hf-mirror.com/"):
            print(
                "[RECOMMENDATION] `hf-mirror.com` is REACHABLE on this server!\n"
                "  You can download datasets & HF models directly on the server without GitHub:\n"
                "  export HF_ENDPOINT=https://hf-mirror.com\n"
                "  python data_prep/download_datasets.py --phase 1A --data_root ../rna_bench_data --prefer_hf_mirror"
            )
        else:
            print(
                "[RECOMMENDATION] External mirrors are blocked on this server.\n"
                "  Run `download_datasets.py` and `precache_hf_models.py` on your local Windows PC,\n"
                "  upload `rna_bench_data/` and `hf_cache/` via WinSCP, and set:\n"
                "  export HF_HOME=/data/han_group/wanghengke/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
            )


if __name__ == "__main__":
    main()
