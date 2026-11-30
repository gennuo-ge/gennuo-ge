# Strict Multi-Model RNA Foundation Model Benchmark (`rna_benchmark`)

全程面向 **Linux GPU 服务器独立运行（无需与本地电脑互通）** 设计的严格 RNA 大模型基础任务横向评测框架，基于 [`sjtugrc/Uni-RNA/downstream_tasks/property`](https://github.com/sjtugrc/Uni-RNA/tree/main/downstream_tasks/property) 定向重构扩展。

> **当前阶段范围**：聚焦 **RNA 核心基础任务**（翻译调控 MRL/TE、APA 可变多聚腺苷酸化、RNA 修饰 m6A/12 类联合修饰、ncRNA/mRNA 亚细胞定位、可编程 RNA 开关、mRNA 半衰期），**不包含 CRISPR On/Off-Target 任务**。

---

## 1. 任务 × 顶尖 RNA 模型矩阵（对标 BEACON、RnaBench、RNA-Scope、mRNABench）

已将主流 RNA Benchmark 论文（**BEACON** NeurIPS 2024、**RnaBench**、**RNA-Scope**、**RiNALMo** Nat Commun 2025、**mRNABench**）中在各任务上表现最强的 RNA 模型全部接入 [`src/encoders/`](src/encoders/__init__.py) 与 [`configs/models/`](configs/models/)，并在 [`configs/task_model_matrix.yaml`](configs/task_model_matrix.yaml) 中建立自动匹配关系：

### 1.1 全任务通用基座模型（所有基础任务必跑）
| 模型配置名 | 模型名称 | 权重标识 | 代表论文与优势定位 |
| :--- | :--- | :--- | :--- |
| `unirna_l16` / `l12` / `l8` | **Uni-RNA** | `pkugrc/Uni-RNA` | 1B 级 RoPE 通用 RNA 大模型 |
| `rinalmo_giga` / `mega` | **RiNALMo** (650M / 150M) | `multimolecule/rinalmo-giga` | RoPE+SwiGLU，RnaBench 与多任务综合 SOTA |
| `rna_fm` | **RNA-FM** | `multimolecule/rnafm` | BEACON / RnaBench / mRNABench 通用基准标杆 |
| `rna_ernie` | **RNAErnie** | `multimolecule/rnaernie` | Motif 连续掩码预训练，BEACON 修饰与功能任务强基线 |
| `ernie_rna` | **ERNIE-RNA** | `multimolecule/ernierna` | 碱基配对注意力偏置，BEACON 调控与结构敏感任务表现突出 |
| `onehot_cnn` / `kmer_mlp` | **无预训练对照** | 从头训练 | 对应 BEACON-B / mRNABench NaiveBaseline，验证预训练真实增益 |

### 1.2 分任务最强特化 RNA 模型（按任务自动调度）
| 任务编号与名称 | 阶段 | 额外调度的该领域表现最强特化模型 | 文献依据 |
| :--- | :--- | :--- | :--- |
| `T01` **5′UTR MRL 预测** | 1A | `utrlm_mrl`, `utrlm_te_el`, `splicebert` | BEACON & mRNABench 中 UTR-LM 与 SpliceBERT 在 5′UTR MRL 领先 |
| `T02` **APA 位点比例预测** | 1A | `splicebert`, `splicebert_h510`, `utrbert_6mer`, `orthrus_base` | BEACON 中 SpliceBERT 居 Isoform 榜首；3UTRBERT/Orthrus 专精 3′UTR/转录本 |
| `T03` **可编程 RNA 开关** | 1A | `rna_msm`, `utrlm_te_el`, `splicebert` | BEACON 合成调控任务高分模型 |
| `T04` **单修饰位点 (m6A)** | 1A | `splicebert`, `splicebert_h510` | BEACON 表中 SpliceBERT 在人类转录本修饰任务排名第一 |
| `T05` **跨修饰种类 (12 类)** | 1A | `splicebert`, `splicebert_h510` | MultiRM / BEACON 12 类修饰联合预测高分模型 |
| `T06` **miRNA 亚细胞定位** | 1A | `rnabert`, `rna_msm` | 短 ncRNA 代表模型（1,011 训练 / 113 测试，**最适合 1 分钟冒烟验证**） |
| `T07` **mRNA 亚细胞定位 (6 组分)** | 1B | `orthrus_base`, `utrbert_6mer`, `splicebert`, `codonbert` | mRNABench 中 Orthrus（Mamba 架构不限长度）在全长 mRNA 定位居首 |
| `T08` **全长 mRNA TE 预测** | 1B | `orthrus_base`, `utrlm_te_el`, `codonbert`, `mrna_fm`, `splicebert` | mRNABench 翻译效率表现最优模型组合 |
| `T09` **全长 mRNA MRL 预测** | 1B | `orthrus_base`, `utrlm_mrl`, `codonbert`, `mrna_fm` | mRNABench 全长核糖体负载表现最优模型组合 |
| `T10` **mRNA 细胞内半衰期** | 1B | `orthrus_base`, `utrlm_te_el`, `utrbert_6mer`, `codonbert` | mRNABench 稳定性/半衰期表现最优模型组合 |

---

## 2. 数据源说明（严格对齐你的 Excel 文档 + Uni-RNA 官方资源包）

1. **数据源 A：`RNA下游任务与Benchmark.xlsx` 对齐目录（多模型横向训练主源）**
   - 目录配置：[`data_prep/datasets_catalog.yaml`](data_prep/datasets_catalog.yaml)，按 Excel 编号 `P03-1` 至 `P10-3` 对齐原始直链，并为所有 BEACON Google Drive 文件内置 **字节级一致的 Hugging Face 镜像源 + 官方 MD5 校验值**。
   - 在内网服务器上配合 `HF_ENDPOINT=https://hf-mirror.com` 和 `--prefer_hf_mirror`，即使无法访问 Google Drive 也能直连下载并自动校验 MD5。
2. **数据源 B：`pkugrc/Uni-RNA` 官方资源包下载器**
   - 脚本：[`data_prep/download_unirna_hf.py`](data_prep/download_unirna_hf.py)。需先在网页端同意 `https://huggingface.co/pkugrc/Uni-RNA` 门禁协议并传入 `HF_TOKEN`。
   - 自动修正上游 README 路径笔误（真实路径为 `pretrain-weights/weights/unirna_L{8,12,16}` 与 `data/*`，无 `resource/` 前缀）。注意：`pkugrc/Uni-RNA/data/*` 仅含测试集，多模型训练请使用数据源 A。

---

## 3. 全程在你的 Linux 服务器上运行的完整步骤（直接复用现有 `unirna` 环境）

针对你服务器上的 `/data/han_group/wanghengke/miniforge3`，**直接复用已有的 `unirna` 环境**（无需重建），再配一个 `hf_rna_bench` 即可通过 `--auto_conda` 自动跨环境一键跑完所有模型：

```bash
# 1. 登录服务器后开启 tmux，克隆代码到工作目录
tmux new -s rna_bench
cd /data/han_group/wanghengke
git clone -b feat/rna-benchmark-phase1 https://github.com/gennuo-ge/gennuo-ge.git
cd gennuo-ge/rna_benchmark

# 2. 一键检查你现有的 unirna / rnafm / cdsbert / ERBR-RNA 环境就绪状态
python scripts/check_server_envs.py

# 3. 在现有 unirna 环境中补齐评估指标库（Uni-RNA 根目录默认未装这两个包）
/data/han_group/wanghengke/miniforge3/envs/unirna/bin/pip install scikit-learn scipy

#    如果你服务器上已有下载好的 unirna_L16 权重，直接软链过来即可免重新下载：
#    mkdir -p weights && ln -s /你的已有路径/unirna_L16 weights/unirna_L16

# 4. 新建 hf_rna_bench 统一运行其余 15 个 BEACON / RnaBench / mRNABench 顶尖模型（不污染旧环境）
conda create -n hf_rna_bench python=3.11 -y
/data/han_group/wanghengke/miniforge3/envs/hf_rna_bench/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
/data/han_group/wanghengke/miniforge3/envs/hf_rna_bench/bin/pip install -r requirements.txt multimolecule huggingface_hub gdown

# 5. 在服务器上直接下载 Phase 1A 基础任务数据（自动校验 MD5，对齐你的 Excel 文档）
export HF_ENDPOINT="https://hf-mirror.com"
export GH_PROXY="https://ghfast.top"
# 若本地还没有 Uni-RNA 权重，取消下一行注释一并拉取：
# export HF_TOKEN="hf_你的HuggingFace只读Token"

conda activate unirna
DATA_ROOT=/data/han_group/wanghengke/rna_bench_data PHASE=1A bash scripts/server_bootstrap_and_download.sh

# 6. 先用最快基础任务 T06 (miRNA 亚细胞定位) 跑 1 分钟跨环境闭环冒烟测试（--auto_conda 自动切换环境！）
python scripts/run_recommended_matrix.py \
  --auto_conda \
  --tasks T06 \
  --data_root /data/han_group/wanghengke/rna_bench_data \
  --gpu 0

# 7. 冒烟通过后，一键跑满 Phase 1A 全部 6 个基础任务 × 各任务最优模型矩阵
python scripts/run_recommended_matrix.py \
  --auto_conda \
  --phase 1A \
  --data_root /data/han_group/wanghengke/rna_bench_data \
  --gpu 0

# 8. 查看自动汇总的双轨排行榜
cat outputs/benchmark/leaderboard.md
```
