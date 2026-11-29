# 严格 RNA 大模型 Benchmark 实施方案

> 基于 `RNA下游任务与Benchmark.xlsx`、`261118_RNA任务体系与Benchmark.pptx` 以及 [`sjtugrc/Uni-RNA`](https://github.com/sjtugrc/Uni-RNA)（重点参考 `downstream_tasks/property`）整理。

---

## 1. 核心设计决策

| 维度 | 最终决策 |
| :--- | :--- |
| **Benchmark 定位** | **模型中立的严格横向评测**，不以单一模型为核心；Uni-RNA（`sjtugrc/Uni-RNA`）作为首个接入模型与代码架构起点 |
| **任务分期** | **Phase 1**：单序列属性回归 / 二分类 / 多标签分类任务；**Phase 2**：结构预测（SSP/CMP 2D 头）与逐碱基任务（CRP/VDP/SpliceAI）；**暂缓**：RNADogma 原始测序数据与 Pretrain MLM 跨模型排名 |
| **模型阵营** | 通用 RNA 基座（Uni-RNA、RNA-FM、RiNALMo、RNAErnie/ERNIE-RNA）+ 任务/区域特化模型（UTR-LM、mRNABERT/CodonBERT、SpliceBERT）+ 长上下文/跨模态模型（Evo 等）+ 无预训练基线（One-hot CNN、k-mer MLP、随机初始化 Transformer） |
| **双轨适配协议** | **Track A（Frozen Probe）**：冻结主干提取表征 + 统一 Probe Head；**Track B（Full Fine-tune）**：全量微调 + 每模型在验证集网格搜索最优 LR；所有主实验跑 **3 个固定随机种子**，报告 `mean ± std` |
| **数据划分与长序列** | 有官方 split 的严格沿用；无公开 split 的按序列同源性聚类（MMseqs2 / k-mer Jaccard）切分并固化 SHA-256 manifest；超长序列按模型原生上下文上限采用统一 `head_tail` 截断或滑窗策略，并在结果表显式标注有效覆盖率 |
| **运行与开发模式** | 本地 `D:\编程\大模型调研` 负责调研文档与代码管理（Git 同步），实际训练与评测在 Linux GPU 服务器/集群执行 |

---

## 2. 分阶段路线图

```mermaid
flowchart LR
    S0["Stage 0: 目录与仓库规范化"] --> S1["Stage 1: 数据集固化与防泄漏审计"]
    S1 --> S2["Stage 2: 统一评测框架搭建"]
    S2 --> S3["Stage 3: 冒烟闭环 (T04 CRISPROnTarget)"]
    S3 --> S4["Stage 4: Phase 1 全量双轨评测"]
    S4 --> S5["Stage 5: Phase 2 扩展 (2D结构/逐碱基)"]
```

---

## 3. Phase 1 任务与模型矩阵

### Batch 1A：开箱即用（官方划分完整、序列长度 ≤ 1024 nt，优先跑通）

| 任务 ID | 任务名称 | 数据集来源 | 样本量 (Train / Val / Test) | 任务头类型 | 核心指标 (主 / 辅) | 适用特化模型示例 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T01` | **5′UTR MRL 预测** | BEACON MeanRibosomeLoading | 76,319 / 7,600 / 7,600 | 单目标回归 (`reg`) | `R²` / Pearson `r`, Spearman | UTR-LM, 通用 RNA FM |
| `T02` | **APA 位点使用比例** | BEACON Isoform | 145,463 / 33,170 / 49,755 | 单目标回归 (`reg`) | `R²` / Pearson `r`, MAE | SpliceBERT, 通用 RNA FM |
| `T03` | **可编程 RNA 开关** | BEACON Programmable Switches | 73,227 / 9,153 / 9,154 | 多目标回归 (`reg`, 3 维) | `R²` (ON/OFF/ON_OFF 均值) | 通用 RNA FM |
| `T04` | **CRISPR 活性预测** | BEACON CRISPROnTarget | 1,453 / 207 / 416 | 单目标回归 (`reg`) | Spearman / Pearson `r` | 通用 RNA FM |
| `T05` | **单修饰位点 (m6A)** | BEACON Modification (中心 A) | 274,190 / 1,500 / 500 | 二分类 (`bin_cls`) | AUROC / AUPRC, MCC | 通用 RNA FM |
| `T06` | **跨修饰种类 (12 类)** | MultiRM / BEACON Modif | 304,661 / 3,599 / 1,200 | 多标签分类 (`multi_label`, 12 维) | 12 类 Macro AUROC / 逐类 AUROC | 通用 RNA FM |
| `T07` | **miRNA 亚细胞定位** | RNALoc-LM `miTrain/miTest` | 1,011 / 113 | 二分类 (`bin_cls`) | Macro F1, ACC / AUROC | 通用 RNA FM |

### Batch 1B：需补齐同源划分或处理全长 mRNA

| 任务 ID | 任务名称 | 数据集来源 | 预处理要求 | 任务头类型 | 核心指标 | 适用特化模型示例 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T08` | **mRNA 亚细胞定位** | Allocator / RNA-Scope mSL | 核对划分；全长 mRNA `head_tail` 截断 | 多标签分类 (`multi_label`, 6 维) | Macro F1 / Micro F1, AUROC | mRNABERT, Evo, 通用 FM |
| `T09` | **mRNA TE 预测** | mRNABench `te_human.parquet` | `homology_split.py` 80% 同源聚类切分 | 单目标回归 (`reg`) | Pearson `r` / Spearman, `R²` | mRNABERT, CodonBERT, Evo |
| `T10` | **mRNA MRL 预测** | mRNABench `mrl-sugimoto.parquet` | `homology_split.py` 80% 同源聚类切分 | 单目标回归 (`reg`) | Pearson `r` / Spearman | mRNABERT, CodonBERT, Evo |
| `T11` | **mRNA 半衰期预测** | mRNABench `mrl-hl-lbkwk.parquet` | `homology_split.py` 同源聚类切分 | 单目标回归 (`reg`) | Pearson `r` / Spearman | mRNABERT, UTR-LM |
| `T12` | **RBP 结合预测** | GraphProt RBP-24 | 24 个 RBP 子集，按原论文规范统一划分 | 二分类 (`bin_cls`) | 24-RBP 均值 AUROC / AUPRC | 通用 RNA FM |

---

## 4. 严格防泄漏与公平性规范

1. **序列规范化与字母表对齐**：所有输入统一转大写 RNA (`A/U/C/G/N`)，由各模型适配器内部按需转 `U -> T`，杜绝小写 `<unk>` Bug。
2. **超长序列处理**：默认采用 `head_tail` 双端截断保留首尾调控区，并在每次测试结果及总榜显式记录有效碱基覆盖率 `mean_token_coverage`。
3. **同源聚类防泄漏划分**：无官方 split 数据集通过 [`data_prep/homology_split.py`](../data_prep/homology_split.py) 以同源簇为单位按 8:1:1 切分并记录 SHA-256 清单。
4. **双轨评测与零测试集泄漏**：验证集网格搜索锁定最优 LR 后，独立运行 `seeds: [0, 1, 2]`，测试集仅在最终评估读取一次；冻结主干全程保持 `.eval()` 模式并按输入 SHA-256 自动缓存特征。
5. **标签反归一化**：开启 `do_norm: true` 时，`StandardScaler` 仅在 `train` 拟合，验证与测试算指标前严格执行 `inverse_transform`。
