"""Encoder registry and factory for multi-model RNA benchmarking."""

from __future__ import annotations

from typing import Any, Callable, Dict

from .base import BaseRNAEncoder
from .baselines import KmerMLPEncoder, OneHotCNNEncoder
from .hf_rna import HFAutoRNAEncoder, NativeRNAFMEncoder, OrthrusEncoder
from .unirna import UniRNAEncoder

# Verified presets from BEACON (NeurIPS 2024), RnaBench, RNA-Scope, and mRNABench
_HF_PRESETS: Dict[str, Dict[str, Any]] = {
    # General ncRNA / RNA foundation models
    "rna_fm": {"base_model_path": "multimolecule/rnafm", "alphabet": "RNA"},
    "rinalmo_giga": {"base_model_path": "multimolecule/rinalmo-giga", "alphabet": "RNA"},
    "rinalmo_mega": {"base_model_path": "multimolecule/rinalmo-mega", "alphabet": "RNA"},
    "rinalmo": {"base_model_path": "multimolecule/rinalmo-giga", "alphabet": "RNA"},
    "rna_ernie": {"base_model_path": "multimolecule/rnaernie", "alphabet": "RNA"},
    "ernie_rna": {"base_model_path": "multimolecule/ernierna", "alphabet": "RNA"},
    "rna_msm": {"base_model_path": "multimolecule/rnamsm", "alphabet": "RNA"},
    "rnabert": {"base_model_path": "multimolecule/rnabert", "alphabet": "RNA"},
    # UTR / Splicing / CDS specialized RNA foundation models
    "utrlm_mrl": {"base_model_path": "multimolecule/utrlm-mrl", "alphabet": "RNA"},
    "utrlm_te_el": {"base_model_path": "multimolecule/utrlm-te_el", "alphabet": "RNA"},
    "utr_lm": {"base_model_path": "multimolecule/utrlm-te_el", "alphabet": "RNA"},
    "utrbert_3mer": {"base_model_path": "multimolecule/utrbert-3mer", "alphabet": "RNA"},
    "utrbert_4mer": {"base_model_path": "multimolecule/utrbert-4mer", "alphabet": "RNA"},
    "utrbert_5mer": {"base_model_path": "multimolecule/utrbert-5mer", "alphabet": "RNA"},
    "utrbert_6mer": {"base_model_path": "multimolecule/utrbert-6mer", "alphabet": "RNA"},
    "splicebert": {"base_model_path": "multimolecule/splicebert", "alphabet": "RNA"},
    "splicebert_h510": {"base_model_path": "multimolecule/splicebert-human.510", "alphabet": "RNA"},
    "mrna_fm": {"base_model_path": "multimolecule/mrnafm", "alphabet": "RNA"},
    "codonbert": {
        "base_model_path": "lhallee/CodonBERT",
        "alphabet": "RNA",
        "kmer": 3,
        "kmer_stride": 3,
    },
}

ENCODER_REGISTRY: Dict[str, Callable[..., BaseRNAEncoder]] = {
    # Non-pretrained controls
    "onehot_cnn": OneHotCNNEncoder,
    "kmer_mlp": KmerMLPEncoder,
    # Uni-RNA (pkugrc/Uni-RNA)
    "unirna": UniRNAEncoder,
    "Uni-RNA": UniRNAEncoder,
    # Orthrus (Mamba full-length mRNA foundation model, #1 in mRNABench)
    "orthrus": OrthrusEncoder,
    # Native RNA-FM package
    "rna_fm_native": NativeRNAFMEncoder,
    # Generic HuggingFace / multimolecule AutoModel
    "hf_automodel": HFAutoRNAEncoder,
}


def build_encoder(model_cfg: Dict[str, Any]) -> BaseRNAEncoder:
    """Instantiate an encoder from a merged configuration dictionary."""
    encoder_type = model_cfg.get("encoder_type") or model_cfg.get("base_model_name", "unirna")

    if encoder_type in _HF_PRESETS:
        merged = {**_HF_PRESETS[encoder_type]}
        for k, v in model_cfg.items():
            if v is not None and v != "":
                merged[k] = v
        return HFAutoRNAEncoder(**merged)

    if encoder_type not in ENCODER_REGISTRY:
        supported = sorted(list(ENCODER_REGISTRY.keys()) + list(_HF_PRESETS.keys()))
        raise ValueError(
            f"Unknown encoder_type='{encoder_type}'. Supported encoders: {supported}"
        )

    cls = ENCODER_REGISTRY[encoder_type]
    return cls(**model_cfg)


__all__ = [
    "BaseRNAEncoder",
    "OneHotCNNEncoder",
    "KmerMLPEncoder",
    "UniRNAEncoder",
    "HFAutoRNAEncoder",
    "OrthrusEncoder",
    "NativeRNAFMEncoder",
    "build_encoder",
]
