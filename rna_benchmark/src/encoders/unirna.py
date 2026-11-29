"""Uni-RNA encoder adapter (compatible with sjtugrc/Uni-RNA unirna_tf)."""

from __future__ import annotations

import logging
import os
import sys
from typing import List, Optional

import torch

from .base import BaseRNAEncoder, pool_hidden_states

_DEFAULT_UNIRNA_REPO = os.environ.get("UR_UNIRNA_PATH", "")
_DEFAULT_UNIRNA_WEIGHTS = os.environ.get("UR_UNIRNA_WEIGHTS", "weights/unirna_L16")


class UniRNAEncoder(BaseRNAEncoder):
    """Adapter for Uni-RNA (L8 / L12 / L16) checkpoints via `unirna_tf` + `transformers`.

    Faithfully preserves Uni-RNA's critical preprocessing rule:
      1. Uppercase all input sequences (lowercase characters become `<unk>` in Uni-RNA).
      2. Normalize uracil `U -> T` for tokenizer compatibility across revisions.
    """

    def __init__(
        self,
        base_model_path: Optional[str] = None,
        unirna_repo_path: Optional[str] = None,
        features_mode: str = "mean_pooling",
        sliding_window_size: int = 0,
        sliding_window_stride: int = 0,
        **kwargs,
    ):
        super().__init__(
            features_mode=features_mode,
            alphabet="DNA",
            sliding_window_size=sliding_window_size,
            sliding_window_stride=sliding_window_stride,
        )
        resolved_repo = unirna_repo_path or _DEFAULT_UNIRNA_REPO
        if resolved_repo and resolved_repo not in sys.path:
            sys.path.insert(0, resolved_repo)

        resolved_weights = base_model_path or _DEFAULT_UNIRNA_WEIGHTS
        logging.info("Initializing UniRNAEncoder from weights: %s", resolved_weights)

        try:
            import unirna_tf  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Could not import `unirna_tf`. Please clone https://github.com/sjtugrc/Uni-RNA "
                "and either run `pip install -e .` inside Uni-RNA or export "
                "`UR_UNIRNA_PATH=/path/to/Uni-RNA`."
            ) from exc

        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_weights)
        self.base_model = AutoModel.from_pretrained(resolved_weights, output_attentions=False)
        self.output_dim = int(self.base_model.config.hidden_size)
        self.base_model_path = resolved_weights

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.base_model.parameters()).device
        formatted = self.format_sequence_alphabet(sequences)  # uppercase + U->T

        encoded = self.tokenizer(
            formatted,
            padding=True,
            return_tensors="pt",
            return_special_tokens_mask=(self.features_mode == "mean_pooling_no_special"),
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        special_mask = (
            encoded["special_tokens_mask"].to(device)
            if "special_tokens_mask" in encoded
            else None
        )

        outputs = self.base_model(input_ids, attention_mask, output_attentions=False)
        return pool_hidden_states(
            outputs.last_hidden_state,
            attention_mask=attention_mask,
            features_mode=self.features_mode,
            special_tokens_mask=special_mask,
        )
