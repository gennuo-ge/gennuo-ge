# 严格 RNA 大模型基础任务 Benchmark 实施方案

> 基于 `RNA下游任务与Benchmark.xlsx`、`261118_RNA任务体系与Benchmark.pptx`、[`sjtugrc/Uni-RNA`](https://github.com/sjtugrc/Uni-RNA) 以及主流评测论文（**BEACON**、**RnaBench**、**RNA-Scope**、**RiNALMo**、**mRNABench**）整理。

---

## 1. 当前阶段范围与核心决策

- **阶段聚焦**：先扎实完成 **10 项核心 RNA 基础性质/调控任务**（翻译 MRL/TE、APA 可变多聚腺苷酸化、RNA 修饰 m6A/12 类联合修饰、ncRNA 与全长 mRNA 亚细胞定位、RNA 开关、mRNA 半衰期），**当前阶段不纳入 CRISPR On/Off-Target 任务**。
- **模型选择策略**：采用 **通用顶尖 RNA 基座（全任务通测） + 各任务文献验证最强特化模型（按任务定向纳入） + 无预训练基线** 的三层对比体系，全部使用公开权重并在服务器上直接拉取。
- **双轨评测协议**：同时评测 **Track A（Frozen Linear Probe，主干锁定 `eval()` + SHA-256 特征缓存）** 与 **Track B（Full Fine-tune，验证集网格搜索最优 LR）**，3 个独立随机种子报告 `mean ± std`。

---

## 2. 基础任务清单与各任务最优 RNA 模型配置表

配置已固化在 [`configs/task_model_matrix.yaml`](../configs/task_model_matrix.yaml)，可通过 [`scripts/run_recommended_matrix.py`](../scripts/run_recommended_matrix.py) 按环境自动调度：

| 任务 ID | 任务名称 | 数据来源 (Excel 编号) | 核心指标 | 通用必测模型 | 该任务追加的顶尖特化模型 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T01` | **5′UTR MRL 预测** | BEACON MRL (`P04-3`) | `R²` | Uni-RNA, RiNALMo, RNA-FM, RNAErnie, ERNIE-RNA, OneHot-CNN | **UTR-LM (`mrl` & `te_el`)**, **SpliceBERT** |
| `T02` | **APA 位点比例预测** | BEACON Isoform (`P10-3`) | `R²` | 同上 | **SpliceBERT (`1024` & `H510`)**, **3UTRBERT-6mer**, **Orthrus** |
| `T03` | **可编程 RNA 开关** | BEACON Switches (`P07-1`) | `R²` | 同上 | **RNA-MSM**, **UTR-LM**, **SpliceBERT** |
| `T04` | **单修饰位点 (m6A)** | BEACON Modif 中心 A (`P08-1`) | `AUROC` | 同上 | **SpliceBERT (`1024` & `H510`)** |
| `T05` | **跨修饰种类 (12 类)** | MultiRM / BEACON (`P08-2`) | `12类 Mean AUROC` | 同上 | **SpliceBERT (`1024` & `H510`)** |
| `T06` | **miRNA 亚细胞定位** | RNALoc-LM (`P06-2`) | `Macro F1` | 同上 | **RNABERT**, **RNA-MSM** |
| `T07` | **mRNA 亚细胞定位** | Allocator / RNA-Scope (`P06-1`) | `Macro F1` | 同上 | **Orthrus**, **3UTRBERT-6mer**, **SpliceBERT**, **CodonBERT** |
| `T08` | **全长 mRNA TE 预测** | mRNABench TE (`P04-2`) | `Pearson r` | 同上 | **Orthrus**, **UTR-LM**, **CodonBERT**, **mRNA-FM**, **SpliceBERT** |
| `T09` | **全长 mRNA MRL 预测** | mRNABench Sugimoto (`P05-1`) | `Pearson r` | 同上 | **Orthrus**, **UTR-LM**, **CodonBERT**, **mRNA-FM** |
| `T10` | **mRNA 半衰期预测** | PERSIST-seq (`P05-2`) | `Pearson r` | 同上 | **Orthrus**, **UTR-LM**, **3UTRBERT-6mer**, **CodonBERT** |
