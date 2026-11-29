"""Dual-Track Training, Frozen Feature Caching, and Strict Evaluation Engine."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import (
    CachedEmbeddingDataset,
    RNADataset,
    SequenceStats,
    collate_rna_batch,
    inverse_scale_array,
    read_data,
    scale_labels,
)
from .heads import FullModel, build_full_model, resolve_task_output_dim
from .metrics import DEFAULT_PRIMARY_METRIC, evaluate_predictions, is_higher_better
from .utils import compute_sha256, load_checkpoint, save_checkpoint, save_json, seed_everything


def _resolve_device(cfg: Dict[str, Any]) -> torch.device:
    if "device" in cfg and isinstance(cfg["device"], torch.device):
        return cfg["device"]
    gpu = int(cfg.get("gpu", 0))
    if gpu >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def _load_split_from_cfg(
    cfg: Dict[str, Any],
    split_path: str,
) -> Tuple[Dict[str, list], SequenceStats, str]:
    file_sha = compute_sha256(split_path)
    data_dict, stats = read_data(
        path=split_path,
        seq_col=cfg.get("seq_column_name", "sequence"),
        label_cols=cfg.get("label_column_name_list", ["label"]),
        seq_col_idx=cfg.get("seq_col_idx"),
        label_col_indices=cfg.get("label_col_indices"),
        has_header=bool(cfg.get("has_header", True)),
        space_separated_labels=bool(cfg.get("space_separated_labels", False)),
        select_label_idx=cfg.get("select_label_idx"),
        filter_center_base=cfg.get("filter_center_base"),
        max_seq_len=cfg.get("max_seq_len"),
        trunc_strategy=cfg.get("trunc_strategy", "head_tail"),
    )
    return data_dict, stats, file_sha


def _embedding_cache_path(cfg: Dict[str, Any], split_sha256: str) -> Path:
    cache_root = Path(cfg.get("embedding_cache_dir", "outputs/.embedding_cache"))
    key_payload = {
        "encoder_type": cfg.get("encoder_type") or cfg.get("base_model_name", "unirna"),
        "base_model_path": cfg.get("base_model_path", ""),
        "features_mode": cfg.get("features_mode", "mean_pooling"),
        "max_seq_len": cfg.get("max_seq_len"),
        "trunc_strategy": cfg.get("trunc_strategy", "head_tail"),
        "sliding_window_size": cfg.get("sliding_window_size", 0),
        "sliding_window_stride": cfg.get("sliding_window_stride", 0),
        "filter_center_base": cfg.get("filter_center_base"),
        "select_label_idx": cfg.get("select_label_idx"),
        "random_init_base": bool(cfg.get("random_init_base", False)),
        "init_seed": int(cfg.get("seed", 0)) if cfg.get("random_init_base", False) else 0,
        "split_sha256": split_sha256,
    }
    digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    model_tag = str(key_payload["encoder_type"]).replace("/", "_")
    return cache_root / f"{model_tag}_{digest}.pt"


@torch.no_grad()
def extract_or_load_embeddings(
    model: FullModel,
    sequences: List[str],
    cfg: Dict[str, Any],
    split_sha256: str,
    device: torch.device,
) -> torch.Tensor:
    """Extract frozen backbone sequence embeddings once and persist to disk keyed by SHA-256."""
    cache_path = _embedding_cache_path(cfg, split_sha256)
    if cache_path.exists():
        cached = torch.load(cache_path, weights_only=True, map_location="cpu")
        if len(cached) == len(sequences):
            logging.info("Loaded cached frozen embeddings (%s) from %s", tuple(cached.shape), cache_path)
            return cached

    logging.info("Extracting frozen embeddings for %d sequences (-> %s)...", len(sequences), cache_path)
    model.encoder.eval()
    infer_bs = int(cfg.get("embed_batch_size") or max(int(cfg.get("batch_size", 64)), 64))
    chunks: List[torch.Tensor] = []
    disable_tqdm = bool(cfg.get("disable_tqdm", False))

    for start in tqdm(range(0, len(sequences), infer_bs), desc="Extracting Embeddings", disable=disable_tqdm):
        batch_seqs = sequences[start : start + infer_bs]
        embs = model.encoder(sequence=batch_seqs).detach().cpu().float()
        chunks.append(embs)

    all_embs = torch.cat(chunks, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(all_embs, tmp_path)
    os.replace(tmp_path, cache_path)
    return all_embs


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    scheduler_type: str = "cosine",
) -> Optional[torch.optim.lr_scheduler.LambdaLR]:
    if scheduler_type == "none" or total_steps <= 1:
        return None
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _run_one_epoch(
    model: FullModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    grad_acc_steps: int = 1,
    max_grad_norm: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
    disable_tqdm: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_outputs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    use_amp = amp_dtype is not None and device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    desc = "Train" if is_train else "Eval"
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for idx, batch in enumerate(tqdm(loader, desc=desc, leave=False, disable=disable_tqdm)):
            labels = batch["label"].to(device)
            if "embedding" in batch:
                inputs = {"embedding": batch["embedding"].to(device)}
            else:
                inputs = {"sequence": batch["sequence"]}

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(**inputs)
                loss = model.compute_loss(outputs, labels)

            if is_train:
                scaled_loss = loss / grad_acc_steps
                if grad_scaler.is_enabled():
                    grad_scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if (idx + 1) % grad_acc_steps == 0 or (idx + 1) == len(loader):
                    if max_grad_norm > 0:
                        if grad_scaler.is_enabled():
                            grad_scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    if grad_scaler.is_enabled():
                        grad_scaler.step(optimizer)
                        grad_scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()

            total_loss += float(loss.detach().item())
            all_outputs.append(outputs.detach().float().cpu().numpy())
            all_targets.append(labels.detach().float().cpu().numpy())

    mean_loss = total_loss / max(1, len(loader))
    logits_np = np.concatenate(all_outputs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return mean_loss, targets_np, logits_np


def _resolve_amp_dtype(cfg: Dict[str, Any]) -> Optional[torch.dtype]:
    amp = str(cfg.get("amp_dtype", "none")).lower()
    if amp == "bf16":
        return torch.bfloat16
    if amp in ("fp16", "float16"):
        return torch.float16
    return None


def train_and_validate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run single-seed training + validation for either Track A (frozen_probe) or Track B (full_ft)."""
    seed = int(cfg.get("seed", 0))
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", False)))
    device = _resolve_device(cfg)

    train_path = cfg.get("train_csv_path")
    if not train_path:
        raise ValueError("`train_csv_path` must be specified for training.")
    val_path = cfg.get("val_csv_path")

    train_dict, train_stats, train_sha = _load_split_from_cfg(cfg, train_path)
    if val_path:
        val_dict, val_stats, val_sha = _load_split_from_cfg(cfg, val_path)
    else:
        val_dict, val_stats, val_sha = None, None, ""

    task_type, output_dim = resolve_task_output_dim(
        str(cfg.get("task_type", "reg")), train_dict["label"]
    )
    primary_metric = cfg.get("primary_metric") or DEFAULT_PRIMARY_METRIC[task_type]
    higher_better = is_higher_better(primary_metric)

    logging.info(
        "Dataset loaded | task_type=%s output_dim=%d primary_metric=%s | train_stats=%s",
        task_type,
        output_dim,
        primary_metric,
        train_stats.to_dict(),
    )

    scaler = None
    if task_type == "reg" and bool(cfg.get("do_norm", False)):
        train_dict["label"], scaler = scale_labels(train_dict["label"], scaler=None)
        if val_dict is not None:
            val_dict["label"], _ = scale_labels(val_dict["label"], scaler=scaler)

    # Build model
    model = build_full_model(cfg, output_dim=output_dim, task_type=task_type)
    model.to(device)

    track = str(cfg.get("track", "full_ft")).lower()
    freeze_backbone = bool(cfg.get("freeze_backbone", track == "frozen_probe"))
    use_cached_embs = freeze_backbone and bool(cfg.get("cache_embeddings", True))

    if freeze_backbone:
        model.freeze_base_model(do_freeze=True)

    param_info = model.parameter_counts()
    logging.info("Track=%s (freeze_backbone=%s, cache=%s) | Params=%s", track, freeze_backbone, use_cached_embs, param_info)

    batch_size = int(cfg.get("batch_size", 64))
    if use_cached_embs:
        train_embs = extract_or_load_embeddings(model, train_dict["sequence"], cfg, train_sha, device)
        train_loader = DataLoader(
            CachedEmbeddingDataset(train_embs, train_dict["label"]),
            batch_size=batch_size,
            shuffle=True,
        )
        if val_dict is not None:
            val_embs = extract_or_load_embeddings(model, val_dict["sequence"], cfg, val_sha, device)
            val_loader = DataLoader(
                CachedEmbeddingDataset(val_embs, val_dict["label"]),
                batch_size=batch_size,
                shuffle=False,
            )
        else:
            val_loader = None
    else:
        train_loader = DataLoader(
            RNADataset(train_dict),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_rna_batch,
        )
        val_loader = (
            DataLoader(
                RNADataset(val_dict),
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_rna_batch,
            )
            if val_dict is not None
            else None
        )

    base_lr = float(cfg.get("base_lr", 1e-5))
    head_lr = float(cfg.get("head_lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.01))

    param_groups = [{"params": [p for p in model.head.parameters() if p.requires_grad], "lr": head_lr}]
    if not freeze_backbone:
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        if enc_params:
            param_groups.insert(0, {"params": enc_params, "lr": base_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    num_epochs = int(cfg.get("num_epochs", 30))
    grad_acc_steps = max(1, int(cfg.get("grad_acc_steps", 1)))
    steps_per_epoch = math.ceil(len(train_loader) / grad_acc_steps)
    scheduler = _build_scheduler(
        optimizer,
        total_steps=num_epochs * steps_per_epoch,
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        scheduler_type=str(cfg.get("lr_scheduler", "cosine")),
    )

    warmup_freeze_epochs = int(cfg.get("warmup_epochs", 0)) if not freeze_backbone else 0
    if warmup_freeze_epochs > 0:
        model.freeze_base_model(do_freeze=True)

    patience = int(cfg.get("patience", 5))
    best_val_score = float("-inf") if higher_better else float("inf")
    best_val_metrics: Dict[str, float] = {}
    best_epoch = -1
    epochs_no_improve = 0

    output_dir = str(cfg.get("output_dir", "outputs/default"))
    os.makedirs(output_dir, exist_ok=True)
    best_ckpt_path = os.path.join(output_dir, "best_model.pt")
    amp_dtype = _resolve_amp_dtype(cfg)
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    disable_tqdm = bool(cfg.get("disable_tqdm", False))
    reg_calc_method = str(cfg.get("reg_calc_method", "feature_wise"))
    label_names = cfg.get("label_names")

    for epoch in range(num_epochs):
        if warmup_freeze_epochs > 0 and epoch == warmup_freeze_epochs:
            logging.info("Unfreezing backbone after %d warmup epochs.", warmup_freeze_epochs)
            model.freeze_base_model(do_freeze=False)

        train_loss, tr_y, tr_out = _run_one_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_acc_steps=grad_acc_steps,
            max_grad_norm=max_grad_norm,
            amp_dtype=amp_dtype,
            disable_tqdm=disable_tqdm,
        )
        tr_y_eval = inverse_scale_array(tr_y, scaler) if task_type == "reg" else tr_y
        tr_out_eval = inverse_scale_array(tr_out, scaler) if task_type == "reg" else tr_out
        train_metrics, _, _ = evaluate_predictions(
            task_type, tr_y_eval, tr_out_eval, reg_calc_method=reg_calc_method, label_names=label_names
        )
        logging.info("Epoch %d/%d | [Train] Loss: %.4f | %s", epoch + 1, num_epochs, train_loss, train_metrics)

        if val_loader is None:
            best_epoch = epoch + 1
            best_val_metrics = train_metrics
            best_val_score = train_metrics[primary_metric]
            save_checkpoint(
                best_ckpt_path,
                model,
                scaler=scaler,
                metadata={"task_type": task_type, "output_dim": output_dim, "epoch": epoch + 1},
                head_only=freeze_backbone,
            )
            continue

        val_loss, va_y, va_out = _run_one_epoch(
            model, val_loader, device, optimizer=None, amp_dtype=amp_dtype, disable_tqdm=disable_tqdm
        )
        va_y_eval = inverse_scale_array(va_y, scaler) if task_type == "reg" else va_y
        va_out_eval = inverse_scale_array(va_out, scaler) if task_type == "reg" else va_out
        val_metrics, _, _ = evaluate_predictions(
            task_type, va_y_eval, va_out_eval, reg_calc_method=reg_calc_method, label_names=label_names
        )
        logging.info("Epoch %d/%d | [Eval]  Loss: %.4f | %s", epoch + 1, num_epochs, val_loss, val_metrics)

        curr_score = val_metrics[primary_metric]
        improved = (curr_score > best_val_score) if higher_better else (curr_score < best_val_score)
        if improved:
            best_val_score = curr_score
            best_val_metrics = val_metrics
            best_epoch = epoch + 1
            epochs_no_improve = 0
            save_checkpoint(
                best_ckpt_path,
                model,
                scaler=scaler,
                metadata={
                    "task_type": task_type,
                    "output_dim": output_dim,
                    "epoch": best_epoch,
                    "val_metrics": best_val_metrics,
                },
                head_only=freeze_backbone,
            )
            logging.info(
                "Saved new best checkpoint (epoch=%d, %s=%.5f)", best_epoch, primary_metric, best_val_score
            )
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                logging.info(
                    "Early stopping triggered after %d epochs without improvement (best %s=%.5f at epoch %d).",
                    patience,
                    primary_metric,
                    best_val_score,
                    best_epoch,
                )
                break

    summary = {
        "seed": seed,
        "track": track,
        "freeze_backbone": freeze_backbone,
        "task_type": task_type,
        "output_dim": output_dim,
        "primary_metric": primary_metric,
        "best_epoch": best_epoch,
        "best_val_score": best_val_score,
        "best_val_metrics": best_val_metrics,
        "best_ckpt_path": best_ckpt_path,
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "train_sequence_stats": train_stats.to_dict(),
        "val_sequence_stats": val_stats.to_dict() if val_stats else None,
        "parameter_counts": param_info,
    }
    save_json(summary, os.path.join(output_dir, "val_summary.json"))
    return summary


def evaluate_on_test(
    cfg: Dict[str, Any],
    checkpoint_path: Optional[str] = None,
    save_predictions: bool = True,
) -> Dict[str, Any]:
    """Evaluate a locked checkpoint ONCE on `infer_csv_path` (strict test isolation)."""
    seed_everything(int(cfg.get("seed", 0)))
    device = _resolve_device(cfg)

    infer_path = cfg.get("infer_csv_path")
    if not infer_path:
        raise ValueError("`infer_csv_path` must be specified for test evaluation.")
    ckpt_path = checkpoint_path or cfg.get("saved_model_path")
    if not ckpt_path:
        raise ValueError("`checkpoint_path` or `saved_model_path` is required for inference.")

    infer_dict, infer_stats, infer_sha = _load_split_from_cfg(cfg, infer_path)

    # Probe checkpoint metadata to reconstruct exact head output_dim and task_type
    raw_ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    meta = raw_ckpt.get("metadata", {}) if isinstance(raw_ckpt, dict) else {}
    task_type = meta.get("task_type")
    output_dim = meta.get("output_dim")

    if task_type is None or output_dim is None:
        task_type, output_dim = resolve_task_output_dim(
            str(cfg.get("task_type", "reg")), infer_dict["label"]
        )

    model = build_full_model(cfg, output_dim=int(output_dim), task_type=str(task_type))
    scaler, _ = load_checkpoint(model, ckpt_path)
    model.to(device)
    model.eval()

    if task_type == "reg" and scaler is not None:
        infer_dict["label"], _ = scale_labels(infer_dict["label"], scaler=scaler)

    track = str(cfg.get("track", "full_ft")).lower()
    freeze_backbone = bool(cfg.get("freeze_backbone", track == "frozen_probe"))
    use_cached_embs = freeze_backbone and bool(cfg.get("cache_embeddings", True))
    batch_size = int(cfg.get("batch_size", 64))

    if use_cached_embs:
        test_embs = extract_or_load_embeddings(model, infer_dict["sequence"], cfg, infer_sha, device)
        test_loader = DataLoader(
            CachedEmbeddingDataset(test_embs, infer_dict["label"]),
            batch_size=batch_size,
            shuffle=False,
        )
    else:
        test_loader = DataLoader(
            RNADataset(infer_dict),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_rna_batch,
        )

    test_loss, te_y, te_out = _run_one_epoch(
        model,
        test_loader,
        device,
        optimizer=None,
        amp_dtype=_resolve_amp_dtype(cfg),
        disable_tqdm=bool(cfg.get("disable_tqdm", False)),
    )
    te_y_eval = inverse_scale_array(te_y, scaler) if task_type == "reg" else te_y
    te_out_eval = inverse_scale_array(te_out, scaler) if task_type == "reg" else te_out

    test_metrics, preds, probs = evaluate_predictions(
        task_type,
        te_y_eval,
        te_out_eval,
        reg_calc_method=str(cfg.get("reg_calc_method", "feature_wise")),
        label_names=cfg.get("label_names"),
    )
    logging.info("[Infer] Loss: %.4f | Coverage: %.2f%% | Metrics: %s",
                 test_loss, infer_stats.mean_token_coverage * 100.0, test_metrics)

    output_dir = str(cfg.get("output_dir", "outputs/default"))
    os.makedirs(output_dir, exist_ok=True)

    if save_predictions:
        pred_df = pd.DataFrame({"sequence_processed": infer_dict["sequence"]})
        y_arr = np.asarray(te_y_eval)
        p_arr = np.asarray(preds)
        if y_arr.ndim == 1 or (y_arr.ndim == 2 and y_arr.shape[1] == 1):
            pred_df["target"] = y_arr.reshape(-1)
            pred_df["pred"] = p_arr.reshape(-1)
            if probs is not None and np.asarray(probs).ndim == 1:
                pred_df["prob"] = np.asarray(probs)
        else:
            for c in range(y_arr.shape[1]):
                pred_df[f"target_{c}"] = y_arr[:, c]
                pred_df[f"pred_{c}"] = p_arr[:, c]
                if probs is not None:
                    pred_df[f"prob_{c}"] = np.asarray(probs)[:, c]
        pred_csv = os.path.join(output_dir, "predicted_result.csv")
        pred_df.to_csv(pred_csv, index=False)

    test_summary = {
        "checkpoint_path": ckpt_path,
        "infer_csv_path": infer_path,
        "infer_sha256": infer_sha,
        "infer_sequence_stats": infer_stats.to_dict(),
        "test_loss": round(test_loss, 5),
        "test_metrics": test_metrics,
    }
    save_json(test_summary, os.path.join(output_dir, "test_summary.json"))
    return test_summary
