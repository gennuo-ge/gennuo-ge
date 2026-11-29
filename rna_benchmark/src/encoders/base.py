"""Abstract base class and sequence/pooling utilities for RNA encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
from torch import nn


def to_kmer_string(seq: str, k: int, stride: int = 1) -> str:
    """Convert an RNA/DNA string into space-separated k-mers (e.g. k=3, stride=3 for codons)."""
    if len(seq) < k:
        return seq
    return " ".join(seq[i : i + k] for i in range(0, len(seq) - k + 1, stride))


def pool_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    features_mode: str = "mean_pooling",
    special_tokens_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pool token-level hidden states [B, L, D] into sequence embeddings [B, D]."""
    if features_mode == "cls_token":
        return hidden_states[:, 0, :]

    if attention_mask is None:
        attention_mask = torch.ones(
            hidden_states.shape[:2], device=hidden_states.device, dtype=torch.float32
        )
    else:
        attention_mask = attention_mask.float()

    if features_mode == "last_token":
        # Useful for causal / autoregressive models (e.g., Evo)
        lengths = attention_mask.sum(dim=1).long().clamp_min(1) - 1
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_indices, lengths, :]

    if features_mode == "mean_pooling_no_special" and special_tokens_mask is not None:
        valid_mask = attention_mask * (1.0 - special_tokens_mask.float())
        # Fallback to attention_mask if a sequence has only special tokens
        empty_rows = valid_mask.sum(dim=1, keepdim=True) == 0
        valid_mask = torch.where(empty_rows, attention_mask, valid_mask)
        mask = valid_mask.unsqueeze(-1)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-8)

    if features_mode in ("mean_pooling", "mean_pooling_no_special"):
        mask = attention_mask.unsqueeze(-1)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-8)

    if features_mode == "max_pooling":
        mask = attention_mask.unsqueeze(-1) > 0
        masked = hidden_states.masked_fill(~mask, -1e9)
        return masked.max(dim=1).values

    raise ValueError(
        f"Unsupported features_mode='{features_mode}'. Choose from: "
        "['mean_pooling', 'mean_pooling_no_special', 'cls_token', 'last_token', 'max_pooling']."
    )


class BaseRNAEncoder(nn.Module, ABC):
    """Unified interface for all pretrained RNA foundation models and non-pretrained baselines."""

    output_dim: int

    def __init__(
        self,
        features_mode: str = "mean_pooling",
        alphabet: str = "RNA",
        sliding_window_size: int = 0,
        sliding_window_stride: int = 0,
    ):
        super().__init__()
        self.features_mode = features_mode
        self.alphabet = alphabet.upper()
        self.sliding_window_size = sliding_window_size
        self.sliding_window_stride = sliding_window_stride

    def format_sequence_alphabet(self, sequences: List[str]) -> List[str]:
        """Convert canonical uppercase RNA strings to the target model's expected alphabet."""
        if self.alphabet == "DNA":
            return [s.upper().replace("U", "T") for s in sequences]
        return [s.upper().replace("T", "U") for s in sequences]

    @abstractmethod
    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        """Encode a batch of sequences (within native context limit) to Tensor[B, D]."""

    def forward(self, **inputs) -> torch.Tensor:
        if "sequence" not in inputs:
            raise KeyError("Encoder forward requires 'sequence' list in inputs.")
        sequences: List[str] = inputs["sequence"]

        if self.sliding_window_size <= 0:
            return self.encode_batch(sequences)

        # Optional sliding-window pooling for ultra-long mRNAs (recommended for Track A)
        win = self.sliding_window_size
        stride = self.sliding_window_stride if self.sliding_window_stride > 0 else max(1, win // 2)

        flat_chunks: List[str] = []
        sample_chunk_counts: List[int] = []
        for seq in sequences:
            if len(seq) <= win:
                chunks = [seq]
            else:
                chunks = [seq[i : i + win] for i in range(0, len(seq) - win + 1, stride)]
                if (len(seq) - win) % stride != 0:
                    chunks.append(seq[-win:])
            flat_chunks.extend(chunks)
            sample_chunk_counts.append(len(chunks))

        chunk_embs = self.encode_batch(flat_chunks)
        pooled: List[torch.Tensor] = []
        offset = 0
        for count in sample_chunk_counts:
            pooled.append(chunk_embs[offset : offset + count].mean(dim=0))
            offset += count
        return torch.stack(pooled, dim=0)

    def backbone_parameters(self):
        """Return parameters belonging to the pretrained backbone."""
        if hasattr(self, "base_model") and isinstance(self.base_model, nn.Module):
            return self.base_model.parameters()
        return self.parameters()

    def metadata(self) -> Dict[str, object]:
        return {
            "encoder_class": self.__class__.__name__,
            "output_dim": self.output_dim,
            "features_mode": self.features_mode,
            "alphabet": self.alphabet,
            "sliding_window_size": self.sliding_window_size,
        }
