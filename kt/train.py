from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from kt.dataset import KTSequenceDataset, load_dataset_splits
from kt.model import AKTConfig, HybridAKT


@dataclass
class TrainConfig:
    dataset_name: str
    run_name: str
    max_len: int = 200
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 2e-2
    grad_clip: float = 1.0
    patience: int = 6
    seed: int = 42
    # Model overrides
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.25
    text_dropout: float = 0.35
    text_noise_std: float = 0.02
    use_text_path: bool = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(
    probs: np.ndarray,
    scores: np.ndarray,
    passed: np.ndarray,
) -> Dict[str, float]:
    """Compute BCE (vs score), ROC-AUC (vs passed), Brier (vs score), and Acc@0.5."""
    if probs.size == 0:
        return {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}

    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y_score = scores.astype(np.float64)
    y_bin = passed.astype(np.int64)

    bce = float(-np.mean(y_score * np.log(p) + (1.0 - y_score) * np.log(1.0 - p)))
    brier = float(np.mean((p - y_score) ** 2))
    acc = float(np.mean((p >= 0.5).astype(np.int64) == y_bin))
    auc = float(roc_auc_score(y_bin, p)) if len(np.unique(y_bin)) > 1 else float("nan")
    return {"n": int(probs.size), "bce": bce, "auc": auc, "brier": brier, "acc": acc}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
) -> Dict[str, float]:
    if loader is None or len(loader.dataset) == 0:
        return {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}

    model.eval()
    all_probs, all_scores, all_passed = [], [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch)
        mask = batch["eval_mask"]
        if not mask.any():
            continue
        all_probs.append(torch.sigmoid(logits[mask]).cpu().numpy())
        all_scores.append(batch["score"][mask].cpu().numpy())
        all_passed.append(batch["passed"][mask].cpu().numpy())

    if not all_probs:
        return {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}

    return compute_metrics(
        np.concatenate(all_probs),
        np.concatenate(all_scores),
        np.concatenate(all_passed),
    )


def evaluate_constant_baseline(
    splits: Dict[str, KTSequenceDataset],
) -> Dict[str, Dict[str, float]]:
    """Predict the train-set mean score on every eval step (sanity floor)."""
    train_scores = [
        splits["train"][i]["score"][splits["train"][i]["eval_mask"]].numpy()
        for i in range(len(splits["train"]))
    ]
    p_mean = float(np.concatenate(train_scores).mean())

    results: Dict[str, Dict[str, float]] = {}
    for split_name in ("val", "test_seen", "test_cold_context"):
        dset = splits[split_name]
        if len(dset) == 0:
            results[split_name] = {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}
            continue
        scores = np.concatenate([dset[i]["score"][dset[i]["eval_mask"]].numpy() for i in range(len(dset))])
        passed = np.concatenate([dset[i]["passed"][dset[i]["eval_mask"]].numpy() for i in range(len(dset))])
        probs = np.full_like(scores, p_mean, dtype=np.float64)
        results[split_name] = compute_metrics(probs, scores, passed)
    return results


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Apply weight decay to linear/projection weights; exclude biases, LayerNorm, embeddings, decay_theta."""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "norm" in name
            or "bias" in name
            or "emb" in name
            or "decay_theta" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_and_evaluate(
    root: str | Path,
    cfg: TrainConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    root = Path(root)
    seed_everything(cfg.seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, stats, cold_concepts = load_dataset_splits(root, cfg.dataset_name, max_len=cfg.max_len)

    train_loader = DataLoader(splits["train"], batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    eval_loaders = {
        name: DataLoader(splits[name], batch_size=cfg.batch_size, shuffle=False) if len(splits[name]) > 0 else None
        for name in ("val", "test_seen", "test_cold_context")
    }

    model_cfg = AKTConfig(
        num_concepts=stats.num_concepts,
        emb_dim=splits["train"].emb_dim,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        text_dropout=cfg.text_dropout,
        text_noise_std=cfg.text_noise_std,
        use_text_path=cfg.use_text_path,
    )
    model = HybridAKT(model_cfg).to(device)
    optimizer = _build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = max(1, cfg.epochs * len(train_loader))
    warmup_steps = max(1, len(train_loader))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_val_bce = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    if verbose:
        print(f"\n>>> Training [{cfg.dataset_name} | {cfg.run_name}] on {device} "
              f"(params={sum(p.numel() for p in model.parameters()):,})")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_steps_eval = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            logits = model(batch)
            mask = batch["eval_mask"]
            if not mask.any():
                continue

            loss = F.binary_cross_entropy_with_logits(logits[mask], batch["score"][mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            n_step = int(mask.sum().item())
            total_loss += loss.item() * n_step
            total_steps_eval += n_step

        train_bce = total_loss / max(1, total_steps_eval)
        val_m = evaluate_model(model, eval_loaders["val"], device)
        history.append({"epoch": epoch, "train_bce": train_bce, "val_bce": val_m["bce"], "val_auc": val_m["auc"]})

        improved = val_m["bce"] < best_val_bce - 1e-4
        if improved:
            best_val_bce = val_m["bce"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            mark = "*" if improved else " "
            print(
                f"  Epoch {epoch:02d}/{cfg.epochs:02d} {mark} | "
                f"train_bce={train_bce:.4f} | val_bce={val_m['bce']:.4f} | "
                f"val_auc={val_m['auc']:.4f} | val_brier={val_m['brier']:.4f}"
            )

        if no_improve >= cfg.patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (best epoch={best_epoch}, val_bce={best_val_bce:.4f})")
            break

    # Restore best checkpoint and evaluate all splits
    model.load_state_dict(best_state)
    final_metrics = {
        name: evaluate_model(model, loader, device)
        for name, loader in eval_loaders.items()
    }

    # Save artifacts for reproducibility and Moodle inference
    out_dir = root / "artifacts" / cfg.dataset_name / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "best_model.pt")
    stats.save(out_dir / "stats.json")
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(asdict(model_cfg), indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"best_epoch": best_epoch, "metrics": final_metrics, "history": history}, indent=2),
        encoding="utf-8",
    )

    return {
        "dataset": cfg.dataset_name,
        "run_name": cfg.run_name,
        "best_epoch": best_epoch,
        "metrics": final_metrics,
        "artifact_dir": str(out_dir),
    }