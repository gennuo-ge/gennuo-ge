"""Encoder registry and factory for multi-model RNA benchmarking."""

from __future__ import annotations

from typing import Any, Callable, Dict

from .base import BaseRNAEncoder
from .baselines import KmerMLPEncoder, OneHotCNNEncoder
from .hf_rna import HFAutoRNAEncoder, NativeRNAFMEncoder
from .unirna import UniRNAEncoder

# Model-family presets over HFAutoRNAEncoder so configs stay concise and self-documenting
_HF_PRESETS: Dict[str, Dict[str, Any]] = {
    "rna_fm": {"base_model_path": "multimolecule/rnafm", "alphabet": "RNA"},
    "rinalmo": {"base_model_path": "multimolecule/rinalmo-giga", "alphabet": "RNA"},
    "utr_lm": {"base_model_path": "multimolecule/utrlm-te_el", "alphabet": "RNA"},
    "ernie_rna": {"base_model_path": "multimolecule/ernierna", "alphabet": "RNA"},
    "splicebert": {"base_model_path": "multimolecule/splicebert", "alphabet": "DNA"},
    "mrnabert": {"base_model_path": "multimolecule/mrnafm", "alphabet": "RNA"},
    "codonbert": {
        "base_model_path": "multimolecule/codonbert",
        "alphabet": "RNA",
        "kmer": 3,
        "kmer_stride": 3,
    },
    "evo": {
        "base_model_path": "togethercomputer/evo-1-8k-base",
        "alphabet": "DNA",
        "features_mode": "last_token",
    },
}

ENCODER_REGISTRY: Dict[str, Callable[..., BaseRNAEncoder]] = {
    # Baselines (no pretraining)
    "onehot_cnn": OneHotCNNEncoder,
    "kmer_mlp": KmerMLPEncoder,
    # Uni-RNA (supports both 'unirna' and legacy 'Uni-RNA' config key)
    "unirna": UniRNAEncoder,
    "Uni-RNA": UniRNAEncoder,
    # Native packages
    "rna_fm_native": NativeRNAFMEncoder,
    # Generic HuggingFace AutoModel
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
    "NativeRNAFMEncoder",
    "build_encoder",
]
