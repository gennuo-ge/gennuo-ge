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

## 3. 本地下载 + WinSCP 上传服务器运行指南（适配服务器无法连 GitHub 场景）

由于服务器无法直连 `github.com`，采用 **Windows 本地拉取代码 → WinSCP 上传到 `/data/han_group/wanghengke/` → 服务器清华源/镜像或离线运行** 的标准流程（仓库已配置 `.gitattributes` 强制 `LF` 换行符，WinSCP 上传不会破坏脚本）：

### Step 1：在本地 Windows 电脑拉取最新代码并上传
在本地终端（如 `D:\编程\大模型调研`）执行：
```powershell
git clone -b feat/rna-benchmark-phase1 https://github.com/gennuo-ge/gennuo-ge.git
```
（或直接在浏览器下载分支压缩包：`https://github.com/gennuo-ge/gennuo-ge/archive/refs/heads/feat/rna-benchmark-phase1.zip` 解压。）
然后用 **WinSCP** 将其中的 `rna_benchmark` 文件夹上传到服务器的 `/data/han_group/wanghengke/rna_benchmark`。

### Step 2：登录服务器一键体检环境与国内镜像连通性
```bash
tmux new -s rna_bench
cd /data/han_group/wanghengke/rna_benchmark

# 自动体检现有 unirna/rnafm 环境、查找已下载的 Uni-RNA 权重、并探测清华源与 hf-mirror.com 连通性
python scripts/check_server_envs.py
```

### Step 3：复用现有 `unirna` 环境并（用清华源）配好 `hf_rna_bench`
```bash
# 1. 给现有的 unirna 环境用清华源补齐评估包（无需访问 GitHub）
/data/han_group/wanghengke/miniforge3/envs/unirna/bin/pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple scikit-learn scipy

#    将你服务器上已有的 Uni-RNA 权重软链到 weights/（路径按 check_server_envs.py 提示替换）：
mkdir -p weights && ln -s /你的已有路径/unirna_L16 weights/unirna_L16

# 2. 新建 hf_rna_bench 承载其余 15 个主流 RNA 大模型（全程走清华源，不经过 GitHub）
conda create -n hf_rna_bench python=3.11 -y
/data/han_group/wanghengke/miniforge3/envs/hf_rna_bench/bin/pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  torch -r requirements.txt multimolecule huggingface_hub
```

### Step 4：下载数据集与模型权重（根据 `check_server_envs.py` 探测结果二选一）

- **情况 A（常见）：服务器连不上 GitHub，但能连通国内 `hf-mirror.com`**
  ```bash
  export HF_ENDPOINT="https://hf-mirror.com"
  conda activate unirna

  # 直接在服务器上通过国内镜像高速下载 Phase 1A 数据集（自动校验官方 MD5）并完成预处理：
  python data_prep/download_datasets.py --phase 1A --data_root ../rna_bench_data --prefer_hf_mirror
  python data_prep/prepare_server_data.py --data_root ../rna_bench_data
  ```
- **情况 B：服务器完全无外网（连 `hf-mirror.com` 也不通）**
  在你的 **本地 Windows 电脑** 上执行下面两条命令，再用 WinSCP 把生成的 `rna_bench_data` 和 `hf_cache` 拖到 `/data/han_group/wanghengke/`：
  ```powershell
  python data_prep\download_datasets.py --phase 1A --data_root D:\编程\大模型调研\rna_bench_data --prefer_hf_mirror
  python scripts\precache_hf_models.py --cache_dir D:\编程\大模型调研\hf_cache
  ```
  上传后在服务器上运行一次预处理并开启离线环境变量：
  ```bash
  conda activate unirna
  python data_prep/prepare_server_data.py --data_root ../rna_bench_data
  export HF_HOME=/data/han_group/wanghengke/hf_cache
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  ```

### Step 5：一键启动跨环境自动评测与生成榜单
```bash
# 1. 先跑最快基础任务 T06 (miRNA 亚细胞定位) 1 分钟验证跨环境全自动闭环
python scripts/run_recommended_matrix.py \
  --auto_conda \
  --tasks T06 \
  --data_root /data/han_group/wanghengke/rna_bench_data \
  --gpu 0

# 2. 验证通过后，一键跑满 Phase 1A 全部 6 个基础任务 × 各任务最优模型矩阵
python scripts/run_recommended_matrix.py \
  --auto_conda \
  --phase 1A \
  --data_root /data/han_group/wanghengke/rna_bench_data \
  --gpu 0

# 3. 查看汇总排行榜
cat outputs/benchmark/leaderboard.md
```
