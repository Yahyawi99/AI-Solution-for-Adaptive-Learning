from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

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
    stride: Optional[int] = None
    early_stop_metric: Literal["val_bce", "val_auc", "composite"] = "val_bce"
    min_lr_ratio: float = 0.05
    ema_decay: Optional[float] = 0.995
    init_from_checkpoint: Optional[str] = None
    # Model overrides
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.25
    text_dropout: float = 0.35
    text_noise_std: float = 0.02
    residual_id_scale: float = 0.25
    concept_id_dropout: float = 0.50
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


class TemperatureScaler(nn.Module):
    """Single positive temperature optimized against validation logits only."""

    def __init__(self) -> None:
        super().__init__()
        self.raw_temperature = nn.Parameter(torch.tensor(0.54132485))

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + 0.05

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 50) -> float:
        logits = logits.detach()
        targets = targets.detach()
        optimizer = torch.optim.LBFGS([self.raw_temperature], lr=0.1, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self(logits), targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().cpu())


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    temperature: float = 1.0,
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
        all_probs.append(torch.sigmoid(logits[mask] / temperature).cpu().numpy())
        all_scores.append(batch["score"][mask].cpu().numpy())
        all_passed.append(batch["passed"][mask].cpu().numpy())

    if not all_probs:
        return {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}

    return compute_metrics(
        np.concatenate(all_probs),
        np.concatenate(all_scores),
        np.concatenate(all_passed),
    )


def fit_temperature_scaler(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
) -> float:
    if loader is None or len(loader.dataset) == 0:
        return 1.0
    model.eval()
    val_logits, val_targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(batch)
            mask = batch["eval_mask"]
            if mask.any():
                val_logits.append(logits[mask])
                val_targets.append(batch["score"][mask])
    if not val_logits:
        return 1.0
    scaler = TemperatureScaler().to(device)
    return scaler.fit(torch.cat(val_logits), torch.cat(val_targets))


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

    splits, stats, cold_concepts = load_dataset_splits(
        root, cfg.dataset_name, max_len=cfg.max_len, stride=cfg.stride
    )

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
        residual_id_scale=cfg.residual_id_scale,
        concept_id_dropout=cfg.concept_id_dropout,
        use_text_path=cfg.use_text_path,
    )
    model = HybridAKT(model_cfg).to(device)
    if cfg.init_from_checkpoint:
        checkpoint = torch.load(cfg.init_from_checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        model_state = model.state_dict()
        warm_start = {
            name: value
            for name, value in checkpoint.items()
            if name.startswith(("q_blocks.", "y_blocks.", "retriever.", "outcome_proj."))
            and name in model_state
            and value.shape == model_state[name].shape
        }
        model.load_state_dict(warm_start, strict=False)
    optimizer = _build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema_model = copy.deepcopy(model) if cfg.ema_decay is not None else None
    if ema_model is not None:
        ema_model.requires_grad_(False)
        ema_model.eval()

    def _update_ema() -> None:
        if ema_model is None:
            return
        decay = cfg.ema_decay
        with torch.no_grad():
            for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                ema_param.lerp_(param, 1.0 - decay)
            for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                ema_buffer.copy_(buffer)

    total_steps = max(1, cfg.epochs * len(train_loader))
    warmup_steps = max(1, len(train_loader))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_val_bce = float("inf")
    best_score = -float("inf")
    best_epoch = 0
    eval_model = ema_model if ema_model is not None else model
    best_state = copy.deepcopy(eval_model.state_dict())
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
            _update_ema()

            n_step = int(mask.sum().item())
            total_loss += loss.item() * n_step
            total_steps_eval += n_step

        train_bce = total_loss / max(1, total_steps_eval)
        val_m = evaluate_model(eval_model, eval_loaders["val"], device)
        history.append({"epoch": epoch, "train_bce": train_bce, "val_bce": val_m["bce"], "val_auc": val_m["auc"]})

        if cfg.early_stop_metric == "val_auc":
            score = val_m["auc"]
        elif cfg.early_stop_metric == "composite":
            score = val_m["auc"] - 0.5 * val_m["bce"]
        else:
            score = -val_m["bce"]
        if not math.isfinite(score):
            score = -val_m["bce"] if math.isfinite(val_m["bce"]) else -float("inf")
        improved = score > best_score + 1e-4
        if improved:
            best_score = score
            best_val_bce = val_m["bce"]
            best_epoch = epoch
            best_state = copy.deepcopy(eval_model.state_dict())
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
    eval_model.load_state_dict(best_state)
    temperature = fit_temperature_scaler(eval_model, eval_loaders["val"], device)
    final_metrics = {
        name: evaluate_model(eval_model, loader, device)
        for name, loader in eval_loaders.items()
    }
    calibrated_metrics = {
        name: evaluate_model(eval_model, loader, device, temperature=temperature)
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
        json.dumps(
            {
                "best_epoch": best_epoch,
                "metrics": final_metrics,
                "calibrated_metrics": calibrated_metrics,
                "temperature": temperature,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dataset": cfg.dataset_name,
        "run_name": cfg.run_name,
        "best_epoch": best_epoch,
        "metrics": final_metrics,
        "calibrated_metrics": calibrated_metrics,
        "temperature": temperature,
        "artifact_dir": str(out_dir),
    }