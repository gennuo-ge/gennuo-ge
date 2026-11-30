# 服务器多环境配置指南（全程 Linux 服务器运行）

不同 RNA 大模型对 `torch`、`transformers`、`flash-attn` 版本要求不同。建议在服务器上仅建 **两个干净的 Conda 环境** 共用同一份 `rna_benchmark` 代码与 `outputs/benchmark` 结果目录：

> 若服务器位于国内高校/实验室网络，建议在 `~/.bashrc` 或当前终端先导出：
> ```bash
> export HF_ENDPOINT="https://hf-mirror.com"
> ```

---

## 1. `unirna_bench`（跑 Uni-RNA L8/L12/L16 及无预训练基线）

```bash
conda create -n unirna_bench python=3.11 -y
conda activate unirna_bench

# 根据服务器 nvidia-smi 支持的 CUDA 版本选择 cu121 / cu124 / cu126
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -U huggingface_hub

# 在服务器上克隆 sjtugrc/Uni-RNA 并以可编辑模式安装 unirna_tf
git clone https://github.com/sjtugrc/Uni-RNA.git ../Uni-RNA
pip install -e ../Uni-RNA

# 拉取 pkugrc/Uni-RNA 预训练权重与官方测试数据包（注意：需先在网页端同意门禁协议并获取 HF_TOKEN）
HF_TOKEN="hf_你的Token" python data_prep/download_unirna_hf.py \
  --local_dir weights/pkugrc_Uni-RNA \
  --what weights_and_data
```
执行完成后，脚本会自动建立软链接 `weights/unirna_L8`、`weights/unirna_L12`、`weights/unirna_L16`，无需额外手改模型配置文件路径。

---

## 2. `hf_rna_bench`（跑 RNA-FM、RiNALMo、UTR-LM、SpliceBERT、mRNABERT、CodonBERT、ERNIE-RNA）

借助 [`multimolecule`](https://huggingface.co/multimolecule) 统一封装，主流开源 RNA 基座模型可以在同一个现代 `transformers` 环境中直接通过 `HF_ENDPOINT` 自动拉取权重并评测：

```bash
conda create -n hf_rna_bench python=3.11 -y
conda activate hf_rna_bench

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install multimolecule huggingface_hub gdown
```

---

## 3. 若计算节点完全无外网（仅登录节点可联网）

1. 在**登录节点**运行 `scripts/server_bootstrap_and_download.sh` 完成数据与 `pkugrc/Uni-RNA` 下载。
2. 在**登录节点**预拉取 Hugging Face 模型缓存到共享盘：
   ```bash
   export HF_HOME="/data/hf_cache"
   python -c "
   import multimolecule
   from transformers import AutoModel, AutoTokenizer
   for m in ['multimolecule/rnafm', 'multimolecule/rinalmo-giga', 'multimolecule/utrlm-te_el', 'multimolecule/splicebert']:
       AutoTokenizer.from_pretrained(m)
       AutoModel.from_pretrained(m)
   "
   ```
3. 在**无网 GPU 计算节点**导出离线环境变量直接运行：
   ```bash
   export HF_HOME="/data/hf_cache"
   export HF_HUB_OFFLINE=1
   export TRANSFORMERS_OFFLINE=1
   ```
