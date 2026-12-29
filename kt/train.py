from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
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
    """Training hyperparameters for DomainAgnosticSemanticAKT."""

    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    patience: int = 6
    balance_sources: bool = True
    seed: int = 42
    num_workers: int = 0
    use_amp: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        return cls(**d)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _roc_auc_fallback(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pure-NumPy ROC-AUC via Mann-Whitney U statistic (fallback if sklearn unavailable)."""
    pos = y_true >= 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_prob, kind="mergesort")
    sorted_probs = y_prob[order]
    sorted_pos = pos[order]
    # Average ranks for ties
    ranks = np.empty(len(y_prob), dtype=np.float64)
    i = 0
    n = len(y_prob)
    while i < n:
        j = i + 1
        while j < n and sorted_probs[j] == sorted_probs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = ranks[sorted_pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute AUC, Accuracy, BCE (log-loss), RMSE, and count on binary predictions."""
    n = int(len(y_true))
    if n == 0:
        return {"auc": float("nan"), "acc": float("nan"), "bce": float("nan"), "rmse": float("nan"), "n": 0}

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
    rmse = float(np.sqrt(np.mean((y_true - y_prob) ** 2)))
    return {
        "auc": round(auc, 5) if not math.isnan(auc) else float("nan"),
        "acc": round(acc, 5),
        "bce": round(bce, 5),
        "rmse": round(rmse, 5),
        "n": n,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_source: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model on a DataLoader. Never passes `source_idx` to the model;
    uses it strictly for post-hoc per-LMS breakdown when multiple LMSs are present.
    """
    model.eval()
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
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

        logits = model(
            q_emb=q_emb,
            y=y,
            aux=aux,
            aux_mask=aux_mask,
            hist_feats=hist_feats,
            pad_mask=pad_mask,
        )
        probs = torch.sigmoid(logits)

        mask_bool = eval_mask > 0.5
        if mask_bool.any():
            all_y.append(y[mask_bool].detach().cpu().numpy())
            all_p.append(probs[mask_bool].detach().cpu().numpy())

            if per_source and "source_idx" in batch:
                src_ids = batch["source_idx"].cpu().numpy()
                y_cpu = y.detach().cpu().numpy()
                p_cpu = probs.detach().cpu().numpy()
                m_cpu = mask_bool.detach().cpu().numpy()
                for b_i, s_id in enumerate(src_ids):
                    mb = m_cpu[b_i]
                    if mb.any():
                        by_src_y.setdefault(int(s_id), []).append(y_cpu[b_i][mb])
                        by_src_p.setdefault(int(s_id), []).append(p_cpu[b_i][mb])

    y_cat = np.concatenate(all_y, axis=0) if all_y else np.zeros((0,), dtype=np.float64)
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

    return result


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
    Train DomainAgnosticSemanticAKT with early stopping on validation AUC,
    save the best checkpoint, and run full test_seen / test_cold / extra evaluations.
    """
    seed_everything(train_cfg.seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(train_cfg.use_amp and dev.type == "cuda")
    pin_mem = dev.type == "cuda"

    train_loader = make_balanced_dataloader(
        splits["train"],
        batch_size=train_cfg.batch_size,
        shuffle=True,
        balance_sources=train_cfg.balance_sources,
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

    model = DomainAgnosticSemanticAKT(model_cfg).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = _build_lr_scheduler(
        optimizer,
        total_epochs=train_cfg.epochs,
        warmup_epochs=train_cfg.warmup_epochs,
        min_lr_ratio=train_cfg.min_lr / max(train_cfg.lr, 1e-12),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if verbose:
        print(
            f"Training DomainAgnosticSemanticAKT | params={model.count_parameters():,} | "
            f"device={dev} | amp={use_amp} | train_windows={len(splits['train']):,}"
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

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(
                    q_emb=q_emb,
                    y=y,
                    aux=aux,
                    aux_mask=aux_mask,
                    hist_feats=hist_feats,
                    pad_mask=pad_mask,
                )
                loss = masked_bce_loss(
                    logits=logits,
                    targets=y,
                    eval_mask=eval_mask,
                    label_smoothing=train_cfg.label_smoothing,
                )

            scaler.scale(loss).backward()
            if train_cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.detach().cpu().item())
            n_batches += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, n_batches)
        val_metrics = (
            evaluate_model(model, eval_loaders["val"], dev, per_source=True)
            if "val" in eval_loaders
            else {"auc": float("nan"), "acc": float("nan"), "bce": train_loss, "rmse": float("nan"), "n": 0}
        )
        elapsed = time.time() - t0

        # Early stopping criterion: maximize val AUC (fallback to -val BCE if AUC is NaN)
        val_auc = val_metrics.get("auc", float("nan"))
        score = val_auc if not math.isnan(val_auc) else -float(val_metrics.get("bce", train_loss))

        record = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "val": val_metrics,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(record)

        improved = score > best_score + 1e-5
        if improved:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_without_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg.to_dict(),
                    "train_config": train_cfg.to_dict(),
                    "normalizer": normalizer.to_dict(),
                    "best_epoch": best_epoch,
                    "best_val_metrics": best_val_metrics,
                },
                ckpt_path,
            )
        else:
            epochs_without_improve += 1

        if verbose:
            star = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{train_cfg.epochs:02d} | lr={current_lr:.2e} | "
                f"train_loss={train_loss:.4f} | val_auc={val_metrics['auc']:.4f} | "
                f"val_acc={val_metrics['acc']:.4f} | val_bce={val_metrics['bce']:.4f} | "
                f"{elapsed:.1f}s{star}"
            )

        if epochs_without_improve >= train_cfg.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    # Reload best weights for final evaluation
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    final_metrics: Dict[str, Any] = {
        "best_epoch": best_epoch,
        "num_parameters": model.count_parameters(),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "splits": {},
    }
    for name, loader in eval_loaders.items():
        final_metrics["splits"][name] = evaluate_model(model, loader, dev, per_source=True)

    (out_path / "metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (out_path / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if verbose:
        print("\nFinal Best-Checkpoint Metrics:")
        for name, m in final_metrics["splits"].items():
            print(
                f"  [{name:12s}] AUC={m['auc']:.4f} | ACC={m['acc']:.4f} | "
                f"BCE={m['bce']:.4f} | RMSE={m['rmse']:.4f} | n={m['n']:,}"
            )

    return final_metrics


def load_trained_model(
    ckpt_path: str | Path,
    device: Optional[str] = None,
) -> Tuple[DomainAgnosticSemanticAKT, AuxNormalizer, Dict[str, Any]]:
    """Load a saved checkpoint for inference or zero-shot cross-LMS evaluation."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = DomainAgnosticSemanticAKT(model_cfg).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    normalizer = AuxNormalizer.from_dict(ckpt["normalizer"])
    return model, normalizer, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Domain-Agnostic Semantic AKT")
    parser.add_argument("--bundle", type=str, required=True, help="Path to prebuilt .pt dataset bundle")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to save checkpoint & metrics")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-encoder-layers", type=int, default=2)
    parser.add_argument("--n-retriever-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-balance-sources", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    splits, normalizer, _ = load_dataset_bundle(args.bundle)
    emb_dim = splits["train"].emb_dim

    model_cfg = ModelConfig(
        emb_dim=emb_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_retriever_layers=args.n_retriever_layers,
        d_ff=args.d_model * 2,
        dropout=args.dropout,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        balance_sources=not args.no_balance_sources,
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
