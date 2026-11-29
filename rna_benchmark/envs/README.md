# Environment Isolation Guide (Linux GPU Server)

RNA foundation models often pin different versions of `torch`, `transformers`, or `flash-attn`. Avoid installing every model's legacy repo into a single conda environment. Instead, use **two clean environments** that both run this same `rna_benchmark` codebase:

## 1. `unirna_bench` (For Uni-RNA L8 / L12 / L16 + Scratch Baselines)

```bash
conda create -n unirna_bench python=3.11 -y
conda activate unirna_bench

# Install PyTorch (CUDA 12.4 / 12.6 depending on your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r rna_benchmark/requirements.txt

# Clone sjtugrc/Uni-RNA and install unirna_tf editable
git clone https://github.com/sjtugrc/Uni-RNA.git /data/models/Uni-RNA
pip install -e /data/models/Uni-RNA

# Download Uni-RNA weights from Hugging Face (https://huggingface.co/pkugrc/Uni-RNA)
pip install -U "huggingface_hub[cli]"
hf download pkugrc/Uni-RNA --include "resource/pretrain-weights/weights/*" --local-dir /data/models/Uni-RNA-hf
export UR_UNIRNA_PATH="/data/models/Uni-RNA"
export UR_UNIRNA_WEIGHTS="/data/models/Uni-RNA-hf/resource/pretrain-weights/weights/unirna_L16"
```

## 2. `hf_rna_bench` (For RNA-FM, RiNALMo, UTR-LM, SpliceBERT, CodonBERT, ERNIE-RNA)

Using [`multimolecule`](https://huggingface.co/multimolecule) allows most mainstream RNA foundation models to share a single modern `transformers` + `torch` environment without legacy `fairseq` conflicts:

```bash
conda create -n hf_rna_bench python=3.11 -y
conda activate hf_rna_bench

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r rna_benchmark/requirements.txt
pip install multimolecule gdown
```

## 3. Isolated / Large Context Models (e.g., Evo)

If evaluating `togethercomputer/evo-1-8k-base` (StripedHyena custom CUDA kernels), create a dedicated `evo_bench` conda environment following Evo's upstream instructions, run `scripts/run_sweep.py --tracks frozen_probe --output_root outputs/benchmark`, and `scripts/aggregate_results.py` will automatically merge all `benchmark_result.json` files across environments into one unified leaderboard!
