# Strict Multi-Model RNA Foundation Model Benchmark (`rna_benchmark`)

全程面向 **Linux GPU 服务器独立运行（无需与本地电脑目录互通）** 设计的严格 RNA 大模型横向评测框架，基于 [`sjtugrc/Uni-RNA/downstream_tasks/property`](https://github.com/sjtugrc/Uni-RNA/tree/main/downstream_tasks/property) 定向重构扩展。

---

## 1. 数据源说明（严格对齐你的 Excel 文档 + Uni-RNA 官方资源包）

我们核查了你的调研表 `RNA下游任务与Benchmark.xlsx` 以及 Hugging Face 上的 [`pkugrc/Uni-RNA`](https://huggingface.co/pkugrc/Uni-RNA) 仓库真实目录结构，本仓库**同时支持两套数据源在服务器上直接拉取**：

### 数据源 A：`RNA下游任务与Benchmark.xlsx` 全量对齐目录（多模型公平训练与评测主数据源）
- 配置文件：[`data_prep/datasets_catalog.yaml`](data_prep/datasets_catalog.yaml)（按 Excel 编号 `P03-1` 至 `P10-3` 一一对应收录全部 23 项任务直链，并补齐了原表中未收录的 `P07-1 ProgrammableRNASwitches` 官方文件）。
- **针对内网/高校服务器连不上 Google Drive 的自动容灾**：
  - 原 Excel 中大量 BEACON 链接指向 `drive.usercontent.google.com`。我们在目录中为每个 BEACON 文件同时配置了 **官方原链接**、**字节级一致的 Hugging Face 镜像源（`jiahaozhang2003/beacon-*`）** 以及 **官方 MD5 校验值**。
  - 在服务器上运行时，可开启 `--prefer_hf_mirror` 并配合 `HF_ENDPOINT=https://hf-mirror.com`（以及 `GH_PROXY` GitHub 加速前缀），无需翻墙即可高速下载，且脚本会自动比对 **MD5 哈希**，100% 保证下载文件与你 Excel 文档中的原始文件字节完全一致。

### 数据源 B：`pkugrc/Uni-RNA` Hugging Face 官方整理资源包
- 下载脚本：[`data_prep/download_unirna_hf.py`](data_prep/download_unirna_hf.py)。
- **两个关键实测注意事项（脚本已自动处理）**：
  1. **门禁权限（Gated Repo）**：`pkugrc/Uni-RNA` 开启了访问申请，需先在浏览器打开 <https://huggingface.co/pkugrc/Uni-RNA> 点一次同意协议，然后在服务器终端传入 `HF_TOKEN=hf_xxx` 即可命令行拉取。
  2. **上游 README 路径勘误与数据范围**：Uni-RNA 的 GitHub README 写的是 `resource/pretrain-weights/weights`，但 HF 仓库实际根目录下**没有 `resource/` 前缀**，真实路径是 `pretrain-weights/weights/unirna_L{8,12,16}` 和 `data/*`（本脚本已按真实路径拉取并自动建立 `weights/unirna_L16` 软链接）。此外，`pkugrc/Uni-RNA/data/*` 下仅存放了 **17 个测试集（`test.csv` / `holdout.csv`，无 `train.csv` 和 `val.csv`）**，仅用于复现 Uni-RNA 自身已微调权重的推理；**多模型横向训练/线性探针请使用数据源 A**。

---

## 2. 全程在 Linux 服务器上运行的完整步骤（零本地传输）

建议在服务器上使用 `tmux`（防止内网 SSH 断连中断下载或训练）：

### Step 1：登录服务器并拉取本仓库代码
```bash
tmux new -s rna_bench

# 直接在服务器上克隆代码
git clone -b feat/rna-benchmark-phase1 https://github.com/gennuo-ge/gennuo-ge.git
cd gennuo-ge/rna_benchmark
```

### Step 2：配置服务器隔离 Conda 环境
详见 [`envs/README.md`](envs/README.md)（使用 `unirna_bench` 跑 Uni-RNA 及无预训练基线，使用 `hf_rna_bench` 跑 RNA-FM / RiNALMo / UTR-LM / SpliceBERT / CodonBERT / ERNIE-RNA）。

### Step 3：在服务器上直接下载数据集 + Uni-RNA 权重
```bash
# 如服务器位于国内高校/机构内网，建议导出国内镜像环境变量：
export HF_ENDPOINT="https://hf-mirror.com"
export GH_PROXY="https://ghfast.top"          # 若直连 raw.githubusercontent.com 较慢可开启
export HF_TOKEN="hf_你的HuggingFace只读Token" # 用于拉取 pkugrc/Uni-RNA 门禁仓库

# 查看全部 23 项与 Excel 一一对应的数据集编号：
python data_prep/download_datasets.py --list

# 方式一：一键拉取 Phase 1A 数据集 + 自动预处理 + 拉取 Uni-RNA 权重与数据包
DATA_ROOT=/data/rna_bench_data PHASE=1A bash scripts/server_bootstrap_and_download.sh

# 方式二：分步按需下载（推荐先拿最小数据集 beacon_crispr_on [P07-2] 跑 2 分钟冒烟闭环）
python data_prep/download_datasets.py \
  --datasets beacon_crispr_on \
  --data_root /data/rna_bench_data \
  --prefer_hf_mirror

# 下载 Phase 1B 全长 mRNA 数据并自动在服务器上完成 80% 序列同源防泄漏切分：
python data_prep/download_datasets.py --phase 1B --data_root /data/rna_bench_data --prefer_hf_mirror
python data_prep/prepare_server_data.py --data_root /data/rna_bench_data

# 下载 Uni-RNA 预训练权重 (L8/L12/L16) 及 Uni-RNA 整理的 data/* 数据包：
python data_prep/download_unirna_hf.py --local_dir weights/pkugrc_Uni-RNA --what weights_and_data
```

> **极端纯断网内网兜底**：若你的 GPU 计算节点完全无外网（仅登录节点有网），只需在**登录节点**执行上述 Step 3 下载到共享存储目录 `/data/rna_bench_data` 和 `weights/`，并在登录节点预先 `AutoModel.from_pretrained(...)` 缓存模型后，在计算节点导出 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 即可全程离线训练评测。

### Step 4：启动严格双轨 Benchmark（Track A 冻结探针 + Track B 全量微调，3 Seeds）
```bash
export RNA_BENCH_DATA_ROOT="/data/rna_bench_data"

# 1. 先跑 T04 (CRISPROnTarget) 快速打通闭环
python scripts/run_sweep.py \
  --task_config configs/tasks/t04_beacon_crispr_on.yaml \
  --model_config configs/models/onehot_cnn.yaml \
  --gpu 0

python scripts/run_sweep.py \
  --task_config configs/tasks/t04_beacon_crispr_on.yaml \
  --model_config configs/models/unirna_l16.yaml \
  --gpu 0

# 2. 批量运行 Phase 1A 套件并自动生成 Markdown/CSV 排行榜
GPU=0 bash scripts/run_phase1a_suite.sh onehot_cnn unirna_l16

# 3. 切换到 hf_rna_bench 环境继续跑其他开源 RNA 大模型（结果自动写入同一 outputs/ 目录）
conda activate hf_rna_bench
GPU=0 bash scripts/run_phase1a_suite.sh rna_fm rinalmo_giga utr_lm splicebert

# 4. 汇总所有模型双轨榜单（含 mean ± std、有效序列覆盖率 %、可训练参数量）
python scripts/aggregate_results.py --output_root outputs/benchmark
cat outputs/benchmark/leaderboard.md
```

---

## 3. 代码内置的 5 项严格公平与防泄漏保障

1. **序列规范化与未知碱基对齐**：自动转大写并将 `T->U`、`X->N`（如 BEACON Isoform 中的 `X` 填充位），再由 DNA 词表模型（Uni-RNA、SpliceBERT、Evo）内部转 `U->T`，彻底杜绝小写字母静默变 `<unk>` 的问题。
2. **多对象 Pickle 与 Parquet 数组列自动兼容**：原生解析 `RNALoc-LM` 单文件三段 `pickle` 流（`[sequences, meta, labels]`），并在同源切分导出 CSV 时自动剥离 `mRNABench` 中逐位点 `ndarray` 辅助列。
3. **Track A 冻结主干 `.eval()` 锁定与 SHA-256 特征缓存**：线性探针训练时强制锁定主干 `eval()` 状态（防止 Dropout 随机噪声与 BatchNorm 漂移），并按数据文件 SHA-256 缓存特征，网格搜索与 3 种子秒级完成。
4. **零测试集泄漏**：`run_sweep.py` 仅在验证集上网格搜索最优学习率，测试集仅用最优验证权重做单次评估。
5. **标签反归一化与覆盖率披露**：开启 `do_norm: true` 时仅在训练集拟合 `StandardScaler`，算指标前严格执行 `inverse_transform`；所有结果表强制披露长序列截断后的有效碱基覆盖率 `Coverage (%)`。
