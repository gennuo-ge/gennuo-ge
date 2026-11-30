#!/usr/bin/env python3
"""Inspect existing conda environments on the Linux GPU server and verify benchmark readiness.

Designed for setups such as `/data/han_group/wanghengke/miniforge3` where environments like
`unirna`, `rnafm`, `cdsbert`, `ERBR-RNA` already exist.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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


def main() -> None:
    p = argparse.ArgumentParser(description="Check server conda environments for RNA Benchmark")
    p.add_argument(
        "--conda_root",
        type=str,
        default=None,
        help="Miniforge/Conda root (auto-detects /data/han_group/wanghengke/miniforge3)",
    )
    p.add_argument(
        "--envs",
        type=str,
        nargs="*",
        default=["unirna", "hf_rna_bench", "rnafm", "cdsbert", "ERBR-RNA"],
        help="Environment names under <conda_root>/envs/ to inspect",
    )
    args = p.parse_args()

    conda_root = detect_conda_root(args.conda_root)
    print(f"=== Inspecting Conda Root: {conda_root} ===\n")

    for env_name in args.envs:
        py_bin = conda_root / "envs" / env_name / "bin" / "python"
        info = probe_env(py_bin)
        if info is None:
            print(f"[{env_name:14s}] NOT FOUND ({py_bin})")
            if env_name == "hf_rna_bench":
                print(
                    "   -> Recommended creation for BEACON/RnaBench/mRNABench HF models:\n"
                    "      conda create -n hf_rna_bench python=3.11 -y && conda activate hf_rna_bench\n"
                    "      pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
                    "      pip install -r requirements.txt multimolecule huggingface_hub\n"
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
            capabilities.append("MultiMolecule (RiNALMo/RNA-FM/UTR-LM/SpliceBERT/RNAErnie/ERNIE-RNA/3UTRBERT)")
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
                f"   Quick fix    : {conda_root}/envs/{env_name}/bin/pip install {' '.join(pip_names)}"
            )
        else:
            print("   Benchmark Core: READY")
        print()


if __name__ == "__main__":
    main()
