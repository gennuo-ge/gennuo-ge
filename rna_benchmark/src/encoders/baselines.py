"""Non-pretrained sequence baselines to quantify genuine RNA pretraining gains."""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn

from .base import BaseRNAEncoder, pool_hidden_states

RNA_VOCAB: Dict[str, int] = {"A": 0, "U": 1, "C": 2, "G": 3, "N": 4}


def sequences_to_onehot(
    sequences: List[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode variable-length RNA strings into padded [B, L, 5] one-hot tensor + [B, L] mask."""
    batch_size = len(sequences)
    max_len = max(len(s) for s in sequences)
    onehot = torch.zeros((batch_size, max_len, 5), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)

    for b, seq in enumerate(sequences):
        s_up = seq.upper().replace("T", "U")
        indices = [RNA_VOCAB.get(ch, 4) for ch in s_up]
        L = len(indices)
        idx_tensor = torch.tensor(indices, dtype=torch.long, device=device)
        onehot[b, :L, :].scatter_(1, idx_tensor.unsqueeze(-1), 1.0)
        mask[b, :L] = 1.0
    return onehot, mask


class _ResDilatedBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class OneHotCNNEncoder(BaseRNAEncoder):
    """Multi-scale 1D Residual Dilated CNN baseline over one-hot RNA sequences."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        features_mode: str = "mean_pooling",
        **kwargs,
    ):
        super().__init__(features_mode=features_mode, alphabet="RNA")
        self.output_dim = hidden_dim
        self.stem = nn.Sequential(
            nn.Conv1d(5, hidden_dim, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        dilations = [2**i for i in range(num_layers)]
        self.blocks = nn.ModuleList(
            [_ResDilatedBlock(hidden_dim, kernel_size=5, dilation=d, dropout=dropout) for d in dilations]
        )

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        onehot, mask = sequences_to_onehot(sequences, device=device)  # [B, L, 5]
        x = onehot.transpose(1, 2)  # [B, 5, L]
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x) * mask.unsqueeze(1)
        hidden = x.transpose(1, 2)  # [B, L, D]
        return pool_hidden_states(hidden, attention_mask=mask, features_mode=self.features_mode)


class KmerMLPEncoder(BaseRNAEncoder):
    """Lightweight k-mer frequency + GC/length composition baseline encoder."""

    def __init__(
        self,
        k: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        features_mode: str = "mean_pooling",
        **kwargs,
    ):
        super().__init__(features_mode=features_mode, alphabet="RNA")
        self.k = k
        self.vocab_size = 4**k
        self.output_dim = hidden_dim
        self._base_map = {"A": 0, "U": 1, "C": 2, "G": 3}
        self.proj = nn.Sequential(
            nn.Linear(self.vocab_size + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def _featurize_one(self, seq: str) -> List[float]:
        s = seq.upper().replace("T", "U")
        counts = [0.0] * self.vocab_size
        valid = 0
        for i in range(max(0, len(s) - self.k + 1)):
            kmer = s[i : i + self.k]
            idx = 0
            ok = True
            for ch in kmer:
                if ch not in self._base_map:
                    ok = False
                    break
                idx = idx * 4 + self._base_map[ch]
            if ok:
                counts[idx] += 1.0
                valid += 1
        denom = float(max(valid, 1))
        freqs = [c / denom for c in counts]
        gc = sum(1 for ch in s if ch in ("G", "C")) / float(max(len(s), 1))
        log_len = float(len(s)) / 1000.0
        return freqs + [gc, log_len]

    def encode_batch(self, sequences: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        feats = torch.tensor(
            [self._featurize_one(s) for s in sequences], dtype=torch.float32, device=device
        )
        return self.proj(feats)
