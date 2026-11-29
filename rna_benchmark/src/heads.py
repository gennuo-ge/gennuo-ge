"""Unified downstream task heads and FullModel wrapper."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import nn

from .encoders import BaseRNAEncoder, build_encoder


class TaskHead(nn.Module):
    """Unified classification/regression head shared identically across all benchmarked models."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        task_type: str = "reg",
        head_arch: str = "linear",
        head_dropout: float = 0.1,
        reg_loss_type: str = "mse",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task_type = task_type
        self.head_arch = head_arch

        if head_arch == "linear":
            self.net = nn.Linear(input_dim, output_dim)
        elif head_arch == "mlp":
            hidden = max(64, input_dim // 2)
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(hidden, output_dim),
            )
        else:
            raise ValueError(f"Unsupported head_arch='{head_arch}'. Expected 'linear' or 'mlp'.")

        if task_type == "reg":
            self.loss_fn = nn.SmoothL1Loss() if reg_loss_type == "huber" else nn.MSELoss()
        elif task_type == "bin_cls" or (task_type == "cls" and output_dim == 1):
            self.loss_fn = nn.BCEWithLogitsLoss()
        elif task_type in ("multi_cls", "cls"):
            self.loss_fn = nn.CrossEntropyLoss()
        elif task_type == "multi_label":
            self.loss_fn = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(
                f"Unsupported task_type='{task_type}'. Expected one of: "
                "['reg', 'bin_cls', 'multi_cls', 'multi_label', 'cls']."
            )

    def forward(self, seq_embedding: torch.Tensor) -> torch.Tensor:
        return self.net(seq_embedding)

    def compute_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(self.loss_fn, (nn.MSELoss, nn.SmoothL1Loss)):
            targets = labels.float()
            if outputs.shape != targets.shape:
                targets = targets.view_as(outputs)
            return self.loss_fn(outputs, targets)

        if isinstance(self.loss_fn, nn.BCEWithLogitsLoss):
            targets = labels.float()
            if targets.dim() == 1 and outputs.dim() == 2 and outputs.shape[1] == 1:
                targets = targets.unsqueeze(-1)
            elif targets.shape != outputs.shape:
                targets = targets.view_as(outputs)
            return self.loss_fn(outputs, targets)

        # CrossEntropyLoss expects class indices [B] of dtype long
        targets = labels
        if targets.dim() == 2 and targets.shape[1] > 1:
            targets = torch.argmax(targets, dim=1)
        elif targets.dim() > 1 and targets.shape[1] == 1:
            targets = targets.squeeze(-1)
        return self.loss_fn(outputs, targets.long())


class FullModel(nn.Module):
    """Combines an RNA sequence encoder with a unified downstream TaskHead."""

    def __init__(
        self,
        encoder: BaseRNAEncoder,
        head: TaskHead,
        random_init_base: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.backbone_frozen = False

        if random_init_base:
            self._reinit_base_model()

    def _reinit_base_model(self) -> None:
        """Re-initialize backbone weights from scratch for non-pretrained architecture ablations."""
        target = getattr(self.encoder, "base_model", self.encoder)
        for module in target.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
                if isinstance(module, nn.Embedding) and getattr(module, "padding_idx", None) is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
                if getattr(module, "weight", None) is not None:
                    nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    def freeze_base_model(self, do_freeze: bool = True) -> None:
        """Freeze or unfreeze backbone parameters and lock backbone eval mode when frozen."""
        self.backbone_frozen = do_freeze
        requires_grad = not do_freeze
        for param in self.encoder.backbone_parameters():
            param.requires_grad = requires_grad
        if do_freeze:
            self.encoder.eval()

    def train(self, mode: bool = True) -> "FullModel":
        super().train(mode)
        # Crucial for strict Linear Probe: keep frozen backbone in eval() so Dropout/BN do not drift
        if mode and self.backbone_frozen:
            self.encoder.eval()
        return self

    def forward(self, **inputs) -> torch.Tensor:
        if "embedding" in inputs:
            features = inputs["embedding"]
        else:
            features = self.encoder(**inputs)
        return self.head(features)

    def compute_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.head.compute_loss(outputs, labels)

    def parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        head_params = sum(p.numel() for p in self.head.parameters())
        return {
            "total_params": total,
            "trainable_params": trainable,
            "head_params": head_params,
        }


def resolve_task_output_dim(task_type: str, sample_labels: list) -> tuple[str, int]:
    """Infer normalized task_type and output_dim from training labels."""
    first = sample_labels[0]
    if task_type == "reg":
        out_dim = len(first) if isinstance(first, (list, tuple)) else 1
        return "reg", out_dim
    if task_type == "multi_label":
        if not isinstance(first, (list, tuple)):
            raise ValueError("multi_label task requires vector labels per sample.")
        return "multi_label", len(first)
    if task_type == "bin_cls":
        return "bin_cls", 1
    if task_type in ("multi_cls", "cls"):
        if isinstance(first, (list, tuple)) and len(first) > 1:
            return "multi_cls", len(first)
        unique_classes = len(set(int(x) for x in sample_labels))
        if unique_classes <= 2:
            return "bin_cls", 1
        return "multi_cls", unique_classes
    raise ValueError(f"Unsupported task_type: {task_type}")


def build_full_model(cfg: Dict[str, Any], output_dim: int, task_type: str) -> FullModel:
    """Construct encoder + unified head from merged run configuration."""
    encoder = build_encoder(cfg)
    head = TaskHead(
        input_dim=encoder.output_dim,
        output_dim=output_dim,
        task_type=task_type,
        head_arch=cfg.get("head_arch", "linear"),
        head_dropout=float(cfg.get("head_dropout", 0.1)),
        reg_loss_type=cfg.get("reg_loss_type", "mse"),
    )
    return FullModel(
        encoder=encoder,
        head=head,
        random_init_base=bool(cfg.get("random_init_base", False)),
    )
