# 服务器多环境复用与配置指南（适配 `/data/han_group/wanghengke/miniforge3`）

你服务器上已安装 Miniforge3 并存在 `unirna`、`rnafm`、`cdsbert`、`ERBR-RNA` 等虚拟环境。**无需重建 `unirna` 环境**，可直接复用现有 `unirna`，再新建一个干净的 `hf_rna_bench` 承载其余 15 个 HuggingFace / MultiMolecule RNA 大模型，从而**不污染你现有的任何旧环境**。

---

## 第一步：一键体检现有服务器环境

进入仓库后直接运行：
```bash
python scripts/check_server_envs.py
```
该脚本会自动扫描 `/data/han_group/wanghengke/miniforge3/envs/{unirna,hf_rna_bench,rnafm,cdsbert,ERBR-RNA}`，检查 `torch`、GPU 数量、`unirna_tf`、`scikit-learn`、`scipy` 等是否齐全，并给出精确到绝对路径的一行修复命令。

---

## 第二步：直接复用你现有的 `unirna` 环境

> **注意**：`sjtugrc/Uni-RNA` 根目录的 `requirements.txt` 默认未包含 `scikit-learn` 和 `scipy`（它们只在 `downstream_tasks/property/requirements.txt` 中）。在现有 `unirna` 环境里补齐这两个轻量评估包即可直接运行：

```bash
conda activate unirna
pip install scikit-learn scipy

# 若尚未下载 pkugrc/Uni-RNA 权重到统一位置（或将已有权重软链到 rna_benchmark/weights/unirna_L16）：
export HF_ENDPOINT="https://hf-mirror.com"
HF_TOKEN="hf_你的Token" python data_prep/download_unirna_hf.py \
  --local_dir weights/pkugrc_Uni-RNA \
  --what weights_and_data
```
（如果你服务器上已经下载过 `unirna_L16` 权重，不需要重复下载，只需在运行前 `export UR_UNIRNA_WEIGHTS=/你的已有路径/unirna_L16` 或 `ln -s /你的已有路径/unirna_L16 weights/unirna_L16` 即可！）

---

## 第三步：新建 1 个统一的 `hf_rna_bench`（承载其余全部主流 RNA 大模型）

虽然你已有独立的 `rnafm`、`cdsbert`、`ERBR-RNA` 环境，但不同旧仓库对底层库版本各异；使用 [`multimolecule`](https://huggingface.co/multimolecule) 只需建 **1 个干净环境** 就能统一跑通 **RiNALMo、RNA-FM、UTR-LM、SpliceBERT、3UTRBERT、RNAErnie、ERNIE-RNA、RNA-MSM、RNABERT、mRNA-FM、CodonBERT、Orthrus** 共 15 个模型：

```bash
conda create -n hf_rna_bench python=3.11 -y
conda activate hf_rna_bench

export HF_ENDPOINT="https://hf-mirror.com"
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install multimolecule huggingface_hub gdown
```
> 若你也想直接用自己现有的 `/data/han_group/wanghengke/miniforge3/envs/rnafm` 跑原生 `fm` 包对照，框架同样预置了 `configs/models/rna_fm_native.yaml`（`--env_group rnafm_native`）。

---

## 第四步：免手动切换环境的自动跨环境调度（`--auto_conda`）

配好 `unirna` 和 `hf_rna_bench` 后，你甚至**不需要手动来回 `conda activate`**！直接在任意环境（如 `base` 或 `unirna`）执行：

```bash
python scripts/run_recommended_matrix.py \
  --auto_conda \
  --conda_root /data/han_group/wanghengke/miniforge3 \
  --tasks T06 \
  --data_root /data/han_group/wanghengke/rna_bench_data \
  --gpu 0
```
调度器会自动把 `unirna_l16` / `onehot_cnn` 分发给 `.../envs/unirna/bin/python`，把 `rinalmo_giga` / `utrlm_mrl` / `splicebert` / `orthrus_base` 等分发给 `.../envs/hf_rna_bench/bin/python`，最后统一汇总到同一份 `leaderboard.md`！
