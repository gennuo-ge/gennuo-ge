# Strict Multi-Model RNA Foundation Model Benchmark (`rna_benchmark`)

Model-neutral, leakage-audited evaluation framework for RNA foundation models, refactored and generalized from [`sjtugrc/Uni-RNA/downstream_tasks/property`](https://github.com/sjtugrc/Uni-RNA/tree/main/downstream_tasks/property).

---

## 1. Recommended Local ↔ Server Organization

Keep your Windows research folder (`D:\编程\大模型调研`) lightweight and sync code via Git to your Linux GPU cluster:

```text
D:\编程\大模型调研\
├── docs\                              # Research slides, Excel tables, literature notes (local only)
│   ├── 261118_RNA任务体系与Benchmark.pptx
│   └── RNA下游任务与Benchmark.xlsx
└── gennuo-ge\rna_benchmark\           # Git-tracked benchmark framework (synced to Linux GPU server)
    ├── configs\
    │   ├── protocols\dual_track.yaml  # Official Track A (Frozen Probe) + Track B (Full FT) + 3 seeds
    │   ├── models\*.yaml              # Uni-RNA (L8/L12/L16), RNA-FM, RiNALMo, UTR-LM, SpliceBERT, CodonBERT, Baselines
    │   └── tasks\t01_*.yaml..t11_*.yaml
    ├── data_prep\
    │   ├── datasets_catalog.yaml      # Verified download URLs extracted from RNA下游任务与Benchmark.xlsx
    │   ├── download_datasets.py       # Automated downloader + SHA-256 provenance manifest
    │   └── homology_split.py          # MMseqs2 / k-mer homology-cluster splitter (8:1:1, zero cluster leakage)
    ├── src\                           # Unified datasets, encoders, heads, metrics, and dual-track engine
    ├── scripts\
    │   ├── run_task.py                # Single training/inference run
    │   ├── run_sweep.py               # Strict Val LR Grid Search -> 3-Seed Locked Test Evaluation
    │   └── aggregate_results.py       # Generates CSV + Markdown Leaderboards
    └── envs\README.md                 # Multi-environment setup guide (Uni-RNA + HuggingFace RNA models)
```

---

## 2. Step-by-Step Quickstart on Linux GPU Server

### Step 1: Set up environments & pull Uni-RNA weights
Follow [`envs/README.md`](envs/README.md) to set up `unirna_bench` (with `sjtugrc/Uni-RNA` and weights from [`pkugrc/Uni-RNA`](https://huggingface.co/pkugrc/Uni-RNA)) and `hf_rna_bench` (with `multimolecule`).

### Step 2: Download Phase 1A Datasets (Start with T04 CRISPR On-Target for 2-minute smoke test)
```bash
cd rna_benchmark

# Inspect all cataloged datasets
python data_prep/download_datasets.py --list

# Download fastest dataset first (T04 CRISPROnTarget: 1,453 train / 207 val / 416 test)
python data_prep/download_datasets.py --datasets beacon_crispr_on --data_root /data/rna_bench_data

# Download remaining Phase 1A ready-to-run datasets
python data_prep/download_datasets.py --phase 1A --data_root /data/rna_bench_data
```

For Phase 1B unsplit datasets (`mrnabench_te`, `mrnabench_mrl`, `persist_halflife`), run homology clustering once and commit the generated `split_manifest.json`:
```bash
python data_prep/download_datasets.py --datasets mrnabench_te --data_root /data/rna_bench_data
python data_prep/homology_split.py \
  --input_path /data/rna_bench_data/mrnabench_te/te_human.parquet \
  --output_dir /data/rna_bench_data/mrnabench_te_split \
  --min_seq_id 0.80
```

### Step 3: Smoke-Test Closed Loop (OneHotCNN Baseline vs Uni-RNA L16 on T04)
```bash
export RNA_BENCH_DATA_ROOT="/data/rna_bench_data"

# 1) Non-pretrained baseline (runs supervised full_ft across 3 seeds after val LR search)
python scripts/run_sweep.py \
  --task_config configs/tasks/t04_beacon_crispr_on.yaml \
  --model_config configs/models/onehot_cnn.yaml \
  --gpu 0

# 2) Uni-RNA L16 (runs BOTH Track A frozen_probe w/ cached embeddings AND Track B full_ft)
UR_UNIRNA_WEIGHTS="/data/models/Uni-RNA-hf/resource/pretrain-weights/weights/unirna_L16" \
python scripts/run_sweep.py \
  --task_config configs/tasks/t04_beacon_crispr_on.yaml \
  --model_config configs/models/unirna_l16.yaml \
  --gpu 0

# 3) External RNA Foundation Models (in hf_rna_bench env)
python scripts/run_sweep.py \
  --task_config configs/tasks/t04_beacon_crispr_on.yaml \
  --model_config configs/models/rna_fm.yaml \
  --gpu 0
```

### Step 4: Generate Unified Leaderboard
```bash
python scripts/aggregate_results.py --output_root outputs/benchmark
```
Outputs `outputs/benchmark/leaderboard.md` and `outputs/benchmark/leaderboard.csv` with `mean ± std`, effective token coverage `%`, trainable parameter counts, and locked validation learning rates.

---

## 3. Strict Fairness & Anti-Leakage Guarantees Built Into Code

1. **Uppercase & Alphabet Safety**: Sequences are canonicalized to uppercase RNA (`A/U/C/G/N`) at load time and converted to `DNA` (`U->T`) inside DNA-tokenized encoders (`UniRNAEncoder`, `SpliceBERT`, `Evo`), preventing silent `<unk>` tokenization bugs.
2. **Frozen Backbone Eval Lock & SHA-256 Feature Cache**: In Track A (`frozen_probe`), `FullModel.train()` keeps the frozen encoder in `.eval()` mode (preventing Dropout noise / BatchNorm drift), and `extract_or_load_embeddings` caches features keyed by the input file's SHA-256 digest.
3. **Zero Test Leakage**: Validation LR search (`run_sweep.py`) never loads `infer_csv_path`. Test sets are evaluated once per seed using the checkpoint that maximized `primary_metric` on `val`.
4. **Leakage-Free Target Scaling**: When `do_norm: true`, `StandardScaler` is fit strictly on `train` and inverse-transformed back to physical units before computing `R²`, `MAE`, and `RMSE` on both `val` and `test`.
5. **Explicit Long-Sequence Coverage Reporting**: Every run logs and saves `mean_token_coverage` (% of original nucleotides retained after `head_tail` truncation) directly into the leaderboard.
