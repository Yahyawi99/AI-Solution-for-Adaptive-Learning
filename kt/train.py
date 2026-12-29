from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from kt.dataset import (
    AuxNormalizer,
    KTSequenceDataset,
    load_dataset_bundle,
    make_balanced_dataloader,
)
from kt.model import DomainAgnosticSemanticAKT, ModelConfig

IDX_TO_SOURCE: Dict[int, str] = {v: k for k, v in KTSequenceDataset.SOURCE_TO_IDX.items()}


@dataclass
class TrainConfig:
    """
    Training hyperparameters for Full Semantic AKT v5 (ID-Free).
    Defaults incorporate sweep-validated transfer winners:
      - Lower peak LR (`4e-4`) + longer cosine horizon (`60` epochs)
      - Stronger semantic regularization (`weight_decay=3e-2`, `sem_diff_weight_decay=0.25`)
      - EMA weight averaging (`use_ema=True`)
      - R-Drop two-pass symmetric KL consistency (`rdrop_alpha=0.3`)
      - Softened N^-0.5 multi-LMS sampling (`balance_power=0.5`)
    """

    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 60
    lr: float = 4e-4
    min_lr: float = 1e-5
    weight_decay: float = 3e-2
    sem_diff_weight_decay: float = 2.5e-1  # Strong ridge shrinkage on 384-d linear difficulty head
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    rdrop_alpha: float = 0.3               # Symmetric KL consistency weight (0.0 disables R-Drop)
    patience: int = 12
    balance_sources: bool = True
    balance_power: float = 0.5             # N^-0.5 softened sampling on joint runs (1.0 = strict 50/50)
    macro_early_stop: bool = True          # Macro-average per-source val AUC on joint runs
    use_ema: bool = True                   # Parameter EMA (with warmup decay)
    ema_decay: float = 0.995
    seed: int = 42
    num_workers: int = 0
    use_amp: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


class _ModelEMA:
    """Lightweight EMA tracker over trainable parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        backup: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _amp_autocast(enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
    sem_diff_weight_decay: float,
) -> List[Dict[str, Any]]:
    """
    3-way AdamW parameter grouping:
      - sem_diff_head.weight -> sem_diff_weight_decay (ridge shrinkage on 384-d concept difficulty)
      - Biases, LayerNorms, BOS, attention decay/bias & semantic-kernel scalars -> 0.0
      - All remaining projection/Transformer weights -> weight_decay
    """
    sem_diff_decay: List[nn.Parameter] = []
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "sem_diff_head.weight":
            sem_diff_decay.append(param)
        elif (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "bos_interaction" in name
            or "log_gamma" in name
            or "sem_bias_scale" in name
            or "sem_kernel_" in name
            or "delta_t_scale" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if sem_diff_decay:
        groups.append({"params": sem_diff_decay, "weight_decay": sem_diff_weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eval_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Binary cross-entropy averaged strictly over steps where eval_mask > 0.5."""
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss_per_step = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    mask = (eval_mask > 0.5).to(loss_per_step.dtype)
    denom = mask.sum().clamp(min=1.0)
    return (loss_per_step * mask).sum() / denom


def masked_binary_sym_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    eval_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Exact, numerically stable symmetric Bernoulli KL divergence for R-Drop:
      0.5 * (KL(p1 || p2) + KL(p2 || p1)) == 0.5 * (sigmoid(z1) - sigmoid(z2)) * (z1 - z2) >= 0.
    Computed in fp32 with zero log(0) risk under mixed precision (AMP).
    """
    z1 = logits1.float()
    z2 = logits2.float()
    sym_kl = 0.5 * (torch.sigmoid(z1) - torch.sigmoid(z2)) * (z1 - z2)
    mask = (eval_mask > 0.5).float()
    denom = mask.sum().clamp(min=1.0)
    return (sym_kl * mask).sum() / denom


def _roc_auc_fallback(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pure-NumPy ROC-AUC via Mann-Whitney U statistic."""
    pos = y_true >= 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_prob, kind="mergesort")
    sorted_probs = y_prob[order]
    sorted_pos = pos[order]
    ranks = np.empty(len(y_prob), dtype=np.float64)
    i = 0
    n = len(y_prob)
    while i < n:
        j = i + 1
        while j < n and sorted_probs[j] == sorted_probs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    rank_sum_pos = ranks[sorted_pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width bins in [0, 1]."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def fit_temperature(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing (weighted) BCE."""
    if len(val_logits) == 0:
        return 1.0
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    y_t = torch.tensor(val_y, dtype=torch.float64)
    w_t = (
        torch.tensor(sample_weights, dtype=torch.float64)
        if sample_weights is not None
        else None
    )
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.1, 10.0)
        per_step = F.binary_cross_entropy_with_logits(logits_t / temp, y_t, reduction="none")
        loss = (per_step * w_t).sum() / w_t.sum().clamp(min=1e-8) if w_t is not None else per_step.mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


def fit_platt_scaling(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Fit 2-parameter Platt scaling `(temperature, bias)` minimizing (weighted) BCE for
    `sigmoid((logit + bias) / temperature)`. Ideal for zero-shot onboarding onto a new
    LMS (e.g., UH2C) to correct platform base-rate shift without retraining any weights.
    """
    if len(val_logits) == 0:
        return 1.0, 0.0
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    y_t = torch.tensor(val_y, dtype=torch.float64)
    w_t = (
        torch.tensor(sample_weights, dtype=torch.float64)
        if sample_weights is not None
        else None
    )
    opt = torch.optim.LBFGS([log_t, bias], lr=0.1, max_iter=60)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.1, 10.0)
        per_step = F.binary_cross_entropy_with_logits((logits_t + bias) / temp, y_t, reduction="none")
        loss = (per_step * w_t).sum() / w_t.sum().clamp(min=1e-8) if w_t is not None else per_step.mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item()), float(bias.item())


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute AUC, Accuracy, BCE (log-loss), Brier, RMSE, ECE-15, and count."""
    n = int(len(y_true))
    if n == 0:
        return {
            "auc": float("nan"),
            "acc": float("nan"),
            "bce": float("nan"),
            "brier": float("nan"),
            "rmse": float("nan"),
            "ece_15": float("nan"),
            "n": 0,
        }

    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    if len(np.unique(y_true >= 0.5)) < 2:
        auc = float("nan")
    else:
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score((y_true >= 0.5).astype(np.int32), y_prob))
        except Exception:
            auc = _roc_auc_fallback(y_true, y_prob)

    preds = (y_prob >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == (y_true >= 0.5).astype(np.float64)))
    bce = float(-np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)))
    brier = float(np.mean((y_true - y_prob) ** 2))
    rmse = float(math.sqrt(brier))
    ece_15 = compute_ece(y_true, y_prob, n_bins=15)
    return {
        "auc": round(auc, 5) if not math.isnan(auc) else float("nan"),
        "acc": round(acc, 5),
        "bce": round(bce, 5),
        "brier": round(brier, 5),
        "rmse": round(rmse, 5),
        "ece_15": round(ece_15, 5),
        "n": n,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_source: bool = True,
    temperature: float = 1.0,
    calib_bias: float = 0.0,
    return_raw: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on a DataLoader. Never passes `source_idx` to the model;
    uses it strictly for post-hoc per-LMS breakdown.
    Applies `sigmoid((logit + calib_bias) / temperature)`.
    """
    model.eval()
    all_y: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    all_src: List[np.ndarray] = []
    by_src_y: Dict[int, List[np.ndarray]] = {}
    by_src_p: Dict[int, List[np.ndarray]] = {}

    for batch in loader:
        q_emb = batch["q_emb"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        aux = batch["aux"].to(device, non_blocking=True)
        aux_mask = batch["aux_mask"].to(device, non_blocking=True)
        hist_feats = batch["hist_feats"].to(device, non_blocking=True)
        pad_mask = batch["pad_mask"].to(device, non_blocking=True)
        eval_mask = batch["eval_mask"].to(device, non_blocking=True)
        log_delta_t = batch["log_delta_t"].to(device, non_blocking=True) if "log_delta_t" in batch else None
        dt_hours = batch["dt_hours"].to(device, non_blocking=True) if "dt_hours" in batch else None

        logits = model(
            q_emb=q_emb,
            y=y,
            aux=aux,
            aux_mask=aux_mask,
            hist_feats=hist_feats,
            pad_mask=pad_mask,
            log_delta_t=log_delta_t,
            dt_hours=dt_hours,
        )
        probs = torch.sigmoid((logits + float(calib_bias)) / float(temperature))

        mask_bool = eval_mask > 0.5
        if mask_bool.any():
            all_y.append(y[mask_bool].detach().cpu().numpy())
            all_logits.append(logits[mask_bool].detach().cpu().numpy())
            all_p.append(probs[mask_bool].detach().cpu().numpy())

            if per_source and "source_idx" in batch:
                src_ids = batch["source_idx"].cpu().numpy()
                y_cpu = y.detach().cpu().numpy()
                p_cpu = probs.detach().cpu().numpy()
                m_cpu = mask_bool.detach().cpu().numpy()
                for b_i, s_id in enumerate(src_ids):
                    mb = m_cpu[b_i]
                    if mb.any():
                        n_m = int(mb.sum())
                        all_src.append(np.full(n_m, int(s_id), dtype=np.int64))
                        by_src_y.setdefault(int(s_id), []).append(y_cpu[b_i][mb])
                        by_src_p.setdefault(int(s_id), []).append(p_cpu[b_i][mb])

    y_cat = np.concatenate(all_y, axis=0) if all_y else np.zeros((0,), dtype=np.float64)
    logits_cat = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0,), dtype=np.float64)
    p_cat = np.concatenate(all_p, axis=0) if all_p else np.zeros((0,), dtype=np.float64)
    result: Dict[str, Any] = compute_binary_metrics(y_cat, p_cat)

    if per_source and len(by_src_y) > 1:
        breakdown: Dict[str, Dict[str, float]] = {}
        for s_id in sorted(by_src_y.keys()):
            s_name = IDX_TO_SOURCE.get(s_id, f"source_{s_id}")
            breakdown[s_name] = compute_binary_metrics(
                np.concatenate(by_src_y[s_id], axis=0),
                np.concatenate(by_src_p[s_id], axis=0),
            )
        result["by_source"] = breakdown

    if return_raw:
        result["_raw"] = {
            "logits": logits_cat,
            "y": y_cat,
            "source_idx": np.concatenate(all_src, axis=0) if all_src else np.zeros_like(y_cat, dtype=np.int64),
        }

    return result


@torch.no_grad()
def calibrate_for_target_lms(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Fit 2-parameter Platt scaling (temperature, bias) on a target LMS validation loader
    without modifying any neural weights (e.g. for zero-shot UH2C onboarding).
    """
    raw = evaluate_model(model, val_loader, device, per_source=False, temperature=1.0, return_raw=True)["_raw"]
    return fit_platt_scaling(raw["logits"], raw["y"])


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _compute_early_stop_score(
    val_metrics: Dict[str, Any],
    train_loss: float,
    macro_early_stop: bool,
) -> float:
    if macro_early_stop and "by_source" in val_metrics:
        src_aucs = [
            float(m["auc"])
            for m in val_metrics["by_source"].values()
            if not math.isnan(float(m.get("auc", float("nan"))))
        ]
        if src_aucs:
            return float(np.mean(src_aucs))
    val_auc = float(val_metrics.get("auc", float("nan")))
    if not math.isnan(val_auc):
        return val_auc
    return -float(val_metrics.get("bce", train_loss))


def train_kt_model(
    splits: Dict[str, KTSequenceDataset],
    normalizer: AuxNormalizer,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    out_dir: str | Path,
    extra_eval_splits: Optional[Dict[str, KTSequenceDataset]] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train Full Semantic AKT v5 with R-Drop consistency, EMA, softened N^-0.5 joint
    sampling, early stopping on (macro) validation AUC, and post-hoc validation
    temperature scaling saved inside `best_model.pt`.
    """
    seed_everything(train_cfg.seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(train_cfg.use_amp and dev.type == "cuda")
    pin_mem = dev.type == "cuda"

    # Keep train vocabs strictly as metadata for Symbolic AI cold-start flags (never fed to model)
    tr_ds = splits["train"]
    eff_model_cfg = ModelConfig.from_dict(model_cfg.to_dict())
    concept_vocab = dict(getattr(tr_ds, "concept_vocab", {}))
    item_vocab = dict(getattr(tr_ds, "item_vocab", {}))

    train_loader = make_balanced_dataloader(
        tr_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        balance_sources=train_cfg.balance_sources,
        balance_power=train_cfg.balance_power,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_mem,
    )
    eval_loaders: Dict[str, DataLoader] = {}
    for split_name in ("val", "test_seen", "test_cold"):
        if split_name in splits and len(splits[split_name]) > 0:
            eval_loaders[split_name] = make_balanced_dataloader(
                splits[split_name],
                batch_size=train_cfg.eval_batch_size,
                shuffle=False,
                balance_sources=False,
                num_workers=train_cfg.num_workers,
                pin_memory=pin_mem,
            )
    if extra_eval_splits:
        for name, ds in extra_eval_splits.items():
            if len(ds) > 0:
                eval_loaders[name] = make_balanced_dataloader(
                    ds,
                    batch_size=train_cfg.eval_batch_size,
                    shuffle=False,
                    balance_sources=False,
                    num_workers=train_cfg.num_workers,
                    pin_memory=pin_mem,
                )

    model = DomainAgnosticSemanticAKT(eff_model_cfg).to(dev)
    param_groups = build_optimizer_param_groups(
        model,
        weight_decay=train_cfg.weight_decay,
        sem_diff_weight_decay=train_cfg.sem_diff_weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=train_cfg.lr)
    scheduler = _build_lr_scheduler(
        optimizer,
        total_epochs=train_cfg.epochs,
        warmup_epochs=train_cfg.warmup_epochs,
        min_lr_ratio=train_cfg.min_lr / max(train_cfg.lr, 1e-12),
    )
    scaler = _make_grad_scaler(enabled=use_amp)
    ema = _ModelEMA(model, decay=train_cfg.ema_decay) if train_cfg.use_ema else None

    if verbose:
        total_p = model.count_parameters()
        print(
            f"Training Full-Semantic AKT v5 (ID-Free) | params={total_p:,} | "
            f"sem_kernel={eff_model_cfg.use_sem_kernel_readout} | sem_bias={eff_model_cfg.use_semantic_bias} | "
            f"rdrop={train_cfg.rdrop_alpha:.2f} | bal_pow={train_cfg.balance_power:.2f} | "
            f"dt_hours={getattr(tr_ds, 'has_dt_hours', False)} | "
            f"device={dev} | amp={use_amp} | ema={train_cfg.use_ema} | train_windows={len(tr_ds):,}"
        )

    best_score = -float("inf")
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    epochs_without_improve = 0
    history: List[Dict[str, Any]] = []
    ckpt_path = out_path / "best_model.pt"

    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            q_emb = batch["q_emb"].to(dev, non_blocking=True)
            y = batch["y"].to(dev, non_blocking=True)
            aux = batch["aux"].to(dev, non_blocking=True)
            aux_mask = batch["aux_mask"].to(dev, non_blocking=True)
            hist_feats = batch["hist_feats"].to(dev, non_blocking=True)
            pad_mask = batch["pad_mask"].to(dev, non_blocking=True)
            eval_mask = batch["eval_mask"].to(dev, non_blocking=True)
            log_delta_t = batch["log_delta_t"].to(dev, non_blocking=True) if "log_delta_t" in batch else None
            dt_hours = batch["dt_hours"].to(dev, non_blocking=True) if "dt_hours" in batch else None

            optimizer.zero_grad(set_to_none=True)
            with _amp_autocast(enabled=use_amp):
                logits1 = model(
                    q_emb=q_emb,
                    y=y,
                    aux=aux,
                    aux_mask=aux_mask,
                    hist_feats=hist_feats,
                    pad_mask=pad_mask,
                    log_delta_t=log_delta_t,
                    dt_hours=dt_hours,
                )
                loss1 = masked_bce_loss(
                    logits=logits1,
                    targets=y,
                    eval_mask=eval_mask,
                    label_smoothing=train_cfg.label_smoothing,
                )
                if train_cfg.rdrop_alpha > 0.0:
                    logits2 = model(
                        q_emb=q_emb,
                        y=y,
                        aux=aux,
                        aux_mask=aux_mask,
                        hist_feats=hist_feats,
                        pad_mask=pad_mask,
                        log_delta_t=log_delta_t,
                        dt_hours=dt_hours,
                    )
                    loss2 = masked_bce_loss(
                        logits=logits2,
                        targets=y,
                        eval_mask=eval_mask,
                        label_smoothing=train_cfg.label_smoothing,
                    )
                    kl_loss = masked_binary_sym_kl(logits1, logits2, eval_mask)
                    loss = 0.5 * (loss1 + loss2) + float(train_cfg.rdrop_alpha) * kl_loss
                else:
                    loss = loss1

            scaler.scale(loss).backward()
            if train_cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            running_loss += float(loss.detach().cpu().item())
            n_batches += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, n_batches)

        eval_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
        with eval_ctx:
            val_metrics = (
                evaluate_model(model, eval_loaders["val"], dev, per_source=True)
                if "val" in eval_loaders
                else {"auc": float("nan"), "acc": float("nan"), "bce": train_loss, "brier": float("nan"), "rmse": float("nan"), "ece_15": float("nan"), "n": 0}
            )
            score = _compute_early_stop_score(
                val_metrics=val_metrics,
                train_loss=train_loss,
                macro_early_stop=train_cfg.macro_early_stop,
            )
            improved = score > best_score + 1e-5
            if improved:
                best_score = score
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_without_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": eff_model_cfg.to_dict(),
                        "train_config": train_cfg.to_dict(),
                        "normalizer": normalizer.to_dict(),
                        "temperature": 1.0,
                        "calib_bias": 0.0,
                        "concept_vocab": concept_vocab,
                        "item_vocab": item_vocab,
                        "best_epoch": best_epoch,
                        "best_val_metrics": best_val_metrics,
                    },
                    ckpt_path,
                )
            else:
                epochs_without_improve += 1

        elapsed = time.time() - t0
        record = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "stop_score": round(score, 5),
            "val": val_metrics,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(record)

        if verbose:
            star = " *" if improved else ""
            src_str = ""
            if "by_source" in val_metrics:
                parts = [f"{k[:3]}={m['auc']:.4f}" for k, m in val_metrics["by_source"].items()]
                src_str = f" ({' '.join(parts)})"
            print(
                f"Epoch {epoch:02d}/{train_cfg.epochs:02d} | lr={current_lr:.2e} | "
                f"loss={train_loss:.4f} | val_auc={val_metrics['auc']:.4f}{src_str} | "
                f"val_bce={val_metrics['bce']:.4f} | {elapsed:.1f}s{star}"
            )

        if epochs_without_improve >= train_cfg.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    # Reload best weights for final evaluation & calibration
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # Fit validation temperature scaling (source-balanced on Joint val) and save inside checkpoint
    temperature = 1.0
    if "val" in eval_loaders:
        val_raw_res = evaluate_model(
            model, eval_loaders["val"], dev, per_source=True, temperature=1.0, return_raw=True
        )
        raw_val = val_raw_res["_raw"]
        sample_weights = None
        if train_cfg.macro_early_stop and len(np.unique(raw_val["source_idx"])) > 1:
            uniq, counts = np.unique(raw_val["source_idx"], return_counts=True)
            inv = {int(u): 1.0 / float(c) for u, c in zip(uniq, counts)}
            sample_weights = np.array([inv[int(s)] for s in raw_val["source_idx"]], dtype=np.float64)
        temperature = fit_temperature(raw_val["logits"], raw_val["y"], sample_weights=sample_weights)

    ckpt["temperature"] = float(temperature)
    ckpt["calib_bias"] = 0.0
    torch.save(ckpt, ckpt_path)

    val_bces = [h["val"]["bce"] for h in history if not math.isnan(h["val"].get("bce", float("nan")))]
    min_val_bce = float(min(val_bces)) if val_bces else float("nan")
    best_ep_val_bce = float(best_val_metrics.get("bce", float("nan")))

    final_metrics: Dict[str, Any] = {
        "architecture": "full_semantic_akt_v5",
        "best_epoch": best_epoch,
        "temperature": round(float(temperature), 5),
        "calib_bias": 0.0,
        "num_parameters": model.count_parameters(),
        "num_id_parameters": 0,
        "min_val_bce": round(min_val_bce, 5) if not math.isnan(min_val_bce) else float("nan"),
        "val_bce_drift": round(best_ep_val_bce - min_val_bce, 5)
        if not (math.isnan(min_val_bce) or math.isnan(best_ep_val_bce))
        else float("nan"),
        "model_config": eff_model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "splits": {},
        "splits_calibrated": {},
    }
    for name, loader in eval_loaders.items():
        final_metrics["splits"][name] = evaluate_model(model, loader, dev, per_source=True, temperature=1.0)
        final_metrics["splits_calibrated"][name] = evaluate_model(
            model, loader, dev, per_source=True, temperature=temperature
        )

    (out_path / "metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (out_path / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\nFinal Best-Checkpoint Metrics (T={temperature:.3f}, "
            f"val_bce_drift={final_metrics['val_bce_drift']:+.4f}):"
        )
        for name, m in final_metrics["splits_calibrated"].items():
            raw_bce = final_metrics["splits"][name]["bce"]
            print(
                f"  [{name:12s}] AUC={m['auc']:.4f} | ACC={m['acc']:.4f} | "
                f"BCE={raw_bce:.4f}->{m['bce']:.4f} | ECE15={m['ece_15']:.4f} | "
                f"RMSE={m['rmse']:.4f} | n={m['n']:,}"
            )
            if "by_source" in m:
                for s_name, sm in m["by_source"].items():
                    s_raw_bce = final_metrics["splits"][name]["by_source"][s_name]["bce"]
                    print(
                        f"    - {s_name:11s}: AUC={sm['auc']:.4f} | ACC={sm['acc']:.4f} | "
                        f"BCE={s_raw_bce:.4f}->{sm['bce']:.4f} | ECE15={sm['ece_15']:.4f} | n={sm['n']:,}"
                    )

    return final_metrics


def load_trained_model(
    ckpt_path: str | Path,
    device: Optional[str] = None,
) -> Tuple[DomainAgnosticSemanticAKT, AuxNormalizer, Dict[str, Any]]:
    """Load a saved checkpoint (temperature, calib_bias & metadata vocabs remain inside `ckpt`)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = DomainAgnosticSemanticAKT(model_cfg).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    normalizer = AuxNormalizer.from_dict(ckpt["normalizer"])
    ckpt.setdefault("temperature", 1.0)
    ckpt.setdefault("calib_bias", 0.0)
    return model, normalizer, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Full Semantic AKT v5 (ID-Free)")
    parser.add_argument("--bundle", type=str, required=True, help="Path to prebuilt .pt dataset bundle")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to save checkpoint & metrics")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--sem-diff-weight-decay", type=float, default=2.5e-1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--rdrop-alpha", type=float, default=0.3)
    parser.add_argument("--balance-power", type=float, default=0.5)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-q-encoder-layers", type=int, default=1)
    parser.add_argument("--n-encoder-layers", type=int, default=2)
    parser.add_argument("--n-retriever-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--emb-dropout", type=float, default=0.15)
    parser.add_argument("--emb-noise-std", type=float, default=0.03)
    parser.add_argument("--no-delta-t", action="store_true")
    parser.add_argument("--no-time-decay", action="store_true")
    parser.add_argument("--no-sem-bias", action="store_true")
    parser.add_argument("--no-sem-kernel", action="store_true")
    parser.add_argument("--no-sem-diff-head", action="store_true")
    parser.add_argument("--no-balance-sources", action="store_true")
    parser.add_argument("--no-macro-early-stop", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    splits, normalizer, _ = load_dataset_bundle(args.bundle)
    emb_dim = splits["train"].emb_dim

    model_cfg = ModelConfig(
        emb_dim=emb_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_q_encoder_layers=args.n_q_encoder_layers,
        n_encoder_layers=args.n_encoder_layers,
        n_retriever_layers=args.n_retriever_layers,
        d_ff=args.d_model * 2,
        dropout=args.dropout,
        emb_dropout=args.emb_dropout,
        emb_noise_std=args.emb_noise_std,
        use_delta_t=not args.no_delta_t,
        use_time_decay=not args.no_time_decay,
        use_semantic_bias=not args.no_sem_bias,
        use_sem_kernel_readout=not args.no_sem_kernel,
        use_semantic_diff_head=not args.no_sem_diff_head,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        sem_diff_weight_decay=args.sem_diff_weight_decay,
        label_smoothing=args.label_smoothing,
        rdrop_alpha=args.rdrop_alpha,
        balance_power=args.balance_power,
        patience=args.patience,
        seed=args.seed,
        balance_sources=not args.no_balance_sources,
        macro_early_stop=not args.no_macro_early_stop,
        use_ema=not args.no_ema,
    )
    train_kt_model(
        splits=splits,
        normalizer=normalizer,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        out_dir=args.out_dir,
        device=args.device,
        verbose=True,
    )


if __name__ == "__main__":
    main()