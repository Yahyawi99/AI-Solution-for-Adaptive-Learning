from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from kt.dataset import (
    DatasetStats,
    KTSequenceDataset,
    load_dataset_splits,
    load_joint_dataset_splits,
    load_kfold_splits,
)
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


@dataclass
class KFoldConfig:
    dataset_name: str
    run_name: str
    n_folds: int = 5
    pool_train_val: bool = True
    max_len: int = 100
    batch_size: int = 32
    epochs: int = 50
    lr: float = 5e-4
    weight_decay: float = 4e-2
    grad_clip: float = 1.0
    patience: int = 12
    seed: int = 42
    stride: Optional[int] = None
    early_stop_metric: Literal["val_bce", "val_auc", "composite"] = "val_auc"
    min_lr_ratio: float = 0.05
    ema_decay: Optional[float] = 0.995
    init_from_checkpoint: Optional[str] = None
    # Model overrides
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.35
    text_dropout: float = 0.35
    text_noise_std: float = 0.02
    residual_id_scale: float = 0.25
    concept_id_dropout: float = 0.50
    use_text_path: bool = True


@dataclass
class JointTrainConfig:
    datasets: Tuple[str, ...] = ("assistments", "delfi22")
    run_name: str = "akt_hybrid_joint"
    max_lens: Dict[str, int] = field(default_factory=lambda: {"assistments": 200, "delfi22": 100})
    strides: Dict[str, Optional[int]] = field(default_factory=lambda: {"assistments": 100, "delfi22": None})
    batch_sizes: Dict[str, int] = field(default_factory=lambda: {"assistments": 64, "delfi22": 32})
    domain_loss_weights: Dict[str, float] = field(default_factory=lambda: {"assistments": 1.0, "delfi22": 0.5})
    early_stop_metrics: Dict[str, str] = field(default_factory=lambda: {"assistments": "val_bce", "delfi22": "val_auc"})
    patiences: Dict[str, int] = field(default_factory=lambda: {"assistments": 8, "delfi22": 10})
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 2e-2
    grad_clip: float = 1.0
    seed: int = 42
    min_lr_ratio: float = 0.05
    ema_decay: Optional[float] = 0.995
    max_steps_per_epoch: Optional[int] = None
    # Five Safeguards toggles
    use_domain_heads: bool = True
    use_domain_emb: bool = True
    use_pcgrad: bool = True
    freeze_converged_domain_loss: bool = True
    # Shared backbone hyperparameters
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.25
    text_dropout: float = 0.20
    text_noise_std: float = 0.01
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
def predict_split(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (probs, scores, passed) over all eval_mask positions."""
    if loader is None or len(loader.dataset) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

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
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    return np.concatenate(all_probs), np.concatenate(all_scores), np.concatenate(all_passed)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    temperature: float = 1.0,
) -> Dict[str, float]:
    probs, scores, passed = predict_split(model, loader, device, temperature=temperature)
    return compute_metrics(probs, scores, passed)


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


def _compute_early_stop_score(val_m: Dict[str, float], metric_name: str) -> float:
    if metric_name == "val_auc":
        score = val_m["auc"]
    elif metric_name == "composite":
        score = val_m["auc"] - 0.5 * val_m["bce"]
    else:
        score = -val_m["bce"]
    if not math.isfinite(score):
        score = -val_m["bce"] if math.isfinite(val_m["bce"]) else -float("inf")
    return float(score)


def _train_single_split(
    splits: Dict[str, KTSequenceDataset],
    stats: DatasetStats,
    cfg: TrainConfig,
    out_dir: Path,
    device: torch.device,
    verbose: bool = True,
    header_label: Optional[str] = None,
) -> Dict[str, object]:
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
        decay = float(cfg.ema_decay)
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
        tag = header_label or f"{cfg.dataset_name} | {cfg.run_name}"
        print(f"\n>>> Training [{tag}] on {device} (params={sum(p.numel() for p in model.parameters()):,})")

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

        score = _compute_early_stop_score(val_m, cfg.early_stop_metric)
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

    eval_model.load_state_dict(best_state)
    temperature = fit_temperature_scaler(eval_model, eval_loaders["val"], device)
    final_metrics = {name: evaluate_model(eval_model, loader, device) for name, loader in eval_loaders.items()}
    calibrated_metrics = {
        name: evaluate_model(eval_model, loader, device, temperature=temperature)
        for name, loader in eval_loaders.items()
    }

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
        "history": history,
        "artifact_dir": str(out_dir),
        "_eval_model": eval_model,
        "_eval_loaders": eval_loaders,
    }


def train_and_evaluate(
    root: str | Path,
    cfg: TrainConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    root = Path(root)
    seed_everything(cfg.seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, stats, _ = load_dataset_splits(root, cfg.dataset_name, max_len=cfg.max_len, stride=cfg.stride)
    out_dir = root / "artifacts" / cfg.dataset_name / cfg.run_name
    res = _train_single_split(splits, stats, cfg, out_dir=out_dir, device=device, verbose=verbose)
    res.pop("_eval_model", None)
    res.pop("_eval_loaders", None)
    return res


def train_and_evaluate_kfold(
    root: str | Path,
    cfg: KFoldConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Optimization 1: Student-grouped K-Fold Cross-Validation with fold-level stats,
    per-fold temperature calibration, mean ± std reporting, and calibrated test ensembling.
    """
    root = Path(root)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds, _ = load_kfold_splits(
        root,
        cfg.dataset_name,
        n_folds=cfg.n_folds,
        max_len=cfg.max_len,
        stride=cfg.stride,
        seed=cfg.seed,
        pool_train_val=cfg.pool_train_val,
    )

    base_out_dir = root / "artifacts" / cfg.dataset_name / cfg.run_name
    base_out_dir.mkdir(parents=True, exist_ok=True)

    fold_records: List[Dict[str, object]] = []
    ensemble_probs: Dict[str, List[np.ndarray]] = {"test_seen": [], "test_cold_context": []}
    ensemble_raw_probs: Dict[str, List[np.ndarray]] = {"test_seen": [], "test_cold_context": []}
    ensemble_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for fold_idx, splits, stats in folds:
        fold_seed = cfg.seed + fold_idx
        seed_everything(fold_seed)
        fold_cfg = TrainConfig(
            dataset_name=cfg.dataset_name,
            run_name=f"{cfg.run_name}_fold{fold_idx}",
            max_len=cfg.max_len,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            grad_clip=cfg.grad_clip,
            patience=cfg.patience,
            seed=fold_seed,
            stride=cfg.stride,
            early_stop_metric=cfg.early_stop_metric,
            min_lr_ratio=cfg.min_lr_ratio,
            ema_decay=cfg.ema_decay,
            init_from_checkpoint=cfg.init_from_checkpoint,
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
        fold_dir = base_out_dir / f"fold_{fold_idx}"
        res = _train_single_split(
            splits,
            stats,
            fold_cfg,
            out_dir=fold_dir,
            device=device,
            verbose=verbose,
            header_label=f"{cfg.dataset_name} | {cfg.run_name} | fold {fold_idx + 1}/{cfg.n_folds}",
        )

        eval_model = res.pop("_eval_model")
        eval_loaders = res.pop("_eval_loaders")
        temp = float(res["temperature"])

        for sp in ("test_seen", "test_cold_context"):
            loader = eval_loaders[sp]
            if loader is not None:
                p_raw, s_arr, y_arr = predict_split(eval_model, loader, device, temperature=1.0)
                p_cal, _, _ = predict_split(eval_model, loader, device, temperature=temp)
                if p_cal.size > 0:
                    ensemble_raw_probs[sp].append(p_raw)
                    ensemble_probs[sp].append(p_cal)
                    ensemble_targets[sp] = (s_arr, y_arr)

        fold_records.append(
            {
                "fold": fold_idx,
                "best_epoch": res["best_epoch"],
                "temperature": temp,
                "metrics": res["metrics"],
                "calibrated_metrics": res["calibrated_metrics"],
                "history": res["history"],
            }
        )

    # Aggregate mean ± std across folds
    def _agg(key: str) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for sp in ("val", "test_seen", "test_cold_context"):
            vals = [f[key][sp] for f in fold_records if f[key][sp]["n"] > 0]
            if not vals:
                out[sp] = {"n": 0, "auc": float("nan"), "auc_std": float("nan"), "bce": float("nan"), "bce_std": float("nan"), "brier": float("nan"), "brier_std": float("nan"), "acc": float("nan"), "acc_std": float("nan")}
                continue
            out[sp] = {
                "n": int(round(float(np.mean([v["n"] for v in vals])))),
                "auc": float(np.nanmean([v["auc"] for v in vals])),
                "auc_std": float(np.nanstd([v["auc"] for v in vals])),
                "bce": float(np.nanmean([v["bce"] for v in vals])),
                "bce_std": float(np.nanstd([v["bce"] for v in vals])),
                "brier": float(np.nanmean([v["brier"] for v in vals])),
                "brier_std": float(np.nanstd([v["brier"] for v in vals])),
                "acc": float(np.nanmean([v["acc"] for v in vals])),
                "acc_std": float(np.nanstd([v["acc"] for v in vals])),
            }
        return out

    fold_mean_raw = _agg("metrics")
    fold_mean_cal = _agg("calibrated_metrics")

    # Compute 5-fold ensemble metrics on held-out test splits
    ensemble_metrics_raw: Dict[str, Dict[str, float]] = {"val": fold_mean_raw["val"]}
    ensemble_metrics_cal: Dict[str, Dict[str, float]] = {"val": fold_mean_cal["val"]}
    for sp in ("test_seen", "test_cold_context"):
        if ensemble_probs[sp]:
            s_arr, y_arr = ensemble_targets[sp]
            p_raw_ens = np.mean(np.stack(ensemble_raw_probs[sp], axis=0), axis=0)
            p_cal_ens = np.mean(np.stack(ensemble_probs[sp], axis=0), axis=0)
            ensemble_metrics_raw[sp] = compute_metrics(p_raw_ens, s_arr, y_arr)
            ensemble_metrics_cal[sp] = compute_metrics(p_cal_ens, s_arr, y_arr)
        else:
            empty_m = {"n": 0, "bce": float("nan"), "auc": float("nan"), "brier": float("nan"), "acc": float("nan")}
            ensemble_metrics_raw[sp] = empty_m
            ensemble_metrics_cal[sp] = empty_m

    payload = {
        "dataset": cfg.dataset_name,
        "run_name": cfg.run_name,
        "n_folds": cfg.n_folds,
        "fold_mean_metrics": fold_mean_raw,
        "fold_mean_calibrated_metrics": fold_mean_cal,
        "ensemble_metrics": ensemble_metrics_raw,
        "ensemble_calibrated_metrics": ensemble_metrics_cal,
        "folds": fold_records,
        "artifact_dir": str(base_out_dir),
    }

    (base_out_dir / "kfold_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (base_out_dir / "kfold_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\n[K-Fold Summary: {cfg.dataset_name} | {cfg.run_name}] "
            f"val_auc={fold_mean_cal['val']['auc']:.4f}±{fold_mean_cal['val']['auc_std']:.4f} | "
            f"test_seen_auc (mean)={fold_mean_cal['test_seen']['auc']:.4f}±{fold_mean_cal['test_seen']['auc_std']:.4f} | "
            f"test_seen_auc (ensemble)={ensemble_metrics_cal['test_seen']['auc']:.4f}"
        )

    return payload


def _infinite_loader(loader: DataLoader) -> Iterator[Dict[str, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def _pcgrad_step_backward(
    model: HybridAKT,
    domain_losses: List[torch.Tensor],
    use_pcgrad: bool,
    rng: random.Random,
) -> Tuple[int, int]:
    """
    Safeguard 4: Project out conflicting per-domain gradients on shared backbone
    parameters (PCGrad) while keeping domain-specific parameter gradients isolated.
    Returns (num_conflicts, num_pairs_checked).
    """
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    shared_flags = [HybridAKT.is_shared_param(n) for n, _ in named_params]

    if len(domain_losses) == 1 or not use_pcgrad:
        total_loss = sum(domain_losses)
        total_loss.backward()
        return 0, 0

    per_domain_grads: List[Tuple[Optional[torch.Tensor], ...]] = []
    for loss_d in domain_losses:
        grads_d = torch.autograd.grad(loss_d, params, retain_graph=False, allow_unused=True)
        per_domain_grads.append(grads_d)

    shared_indices = [i for i, is_sh in enumerate(shared_flags) if is_sh]
    shared_shapes = [params[i].shape for i in shared_indices]
    shared_numels = [params[i].numel() for i in shared_indices]

    # Flatten shared gradients per domain
    shared_vecs: List[torch.Tensor] = []
    for grads_d in per_domain_grads:
        parts = [
            grads_d[i].reshape(-1) if grads_d[i] is not None else torch.zeros(shared_numels[k], device=params[i].device, dtype=params[i].dtype)
            for k, i in enumerate(shared_indices)
        ]
        shared_vecs.append(torch.cat(parts, dim=0))

    n_dom = len(shared_vecs)
    proj_vecs = [v.clone() for v in shared_vecs]
    conflicts = 0
    pairs_checked = 0

    for i in range(n_dom):
        other_indices = [j for j in range(n_dom) if j != i]
        rng.shuffle(other_indices)
        for j in other_indices:
            pairs_checked += 1
            dot = torch.dot(proj_vecs[i], shared_vecs[j])
            if float(dot.item()) < 0.0:
                conflicts += 1
                denom = shared_vecs[j].pow(2).sum() + 1e-12
                proj_vecs[i] = proj_vecs[i] - (dot / denom) * shared_vecs[j]

    combined_shared = torch.stack(proj_vecs, dim=0).sum(dim=0)

    # Write projected shared gradients back to .grad
    offset = 0
    for idx, shape, numel in zip(shared_indices, shared_shapes, shared_numels):
        params[idx].grad = combined_shared[offset : offset + numel].view(shape).clone()
        offset += numel

    # Sum isolated domain-specific gradients without interference
    for idx, is_sh in enumerate(shared_flags):
        if is_sh:
            continue
        non_none = [grads_d[idx] for grads_d in per_domain_grads if grads_d[idx] is not None]
        if non_none:
            params[idx].grad = torch.stack(non_none, dim=0).sum(dim=0)
        else:
            params[idx].grad = None

    return conflicts, pairs_checked


def train_and_evaluate_joint(
    root: str | Path,
    cfg: JointTrainConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Optimization 2: Joint Multi-Source Training with Five Safeguards Against Negative Transfer:
      1. Per-domain feature normalization + disjoint offset concept vocabularies
      2. Domain conditioning (domain_emb) + per-domain prediction heads (domain_heads)
      3. Balanced per-domain step sampling + decoupled per-domain loss weighting
      4. PCGrad conflict-aware gradient projection on shared backbone + gradient clipping
      5. Per-domain early stopping, independent best checkpoints, and per-domain calibration
    """
    root = Path(root)
    seed_everything(cfg.seed)
    rng = random.Random(cfg.seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_domain_splits, per_domain_stats, _, total_vocab_size = load_joint_dataset_splits(
        root,
        dataset_names=cfg.datasets,
        max_lens=cfg.max_lens,
        strides=cfg.strides,
    )

    train_loaders = {
        ds: DataLoader(
            per_domain_splits[ds]["train"],
            batch_size=cfg.batch_sizes.get(ds, 64),
            shuffle=True,
            drop_last=False,
        )
        for ds in cfg.datasets
    }
    eval_loaders = {
        ds: {
            sp: DataLoader(
                per_domain_splits[ds][sp],
                batch_size=cfg.batch_sizes.get(ds, 64),
                shuffle=False,
            )
            if len(per_domain_splits[ds][sp]) > 0
            else None
            for sp in ("val", "test_seen", "test_cold_context")
        }
        for ds in cfg.datasets
    }

    emb_dim = per_domain_splits[cfg.datasets[0]]["train"].emb_dim
    model_cfg = AKTConfig(
        num_concepts=total_vocab_size,
        emb_dim=emb_dim,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        text_dropout=cfg.text_dropout,
        text_noise_std=cfg.text_noise_std,
        residual_id_scale=cfg.residual_id_scale,
        concept_id_dropout=cfg.concept_id_dropout,
        use_text_path=cfg.use_text_path,
        num_domains=len(cfg.datasets),
        use_domain_heads=cfg.use_domain_heads,
        use_domain_emb=cfg.use_domain_emb,
    )
    model = HybridAKT(model_cfg).to(device)
    optimizer = _build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)

    ema_model = copy.deepcopy(model) if cfg.ema_decay is not None else None
    if ema_model is not None:
        ema_model.requires_grad_(False)
        ema_model.eval()

    def _update_ema() -> None:
        if ema_model is None:
            return
        decay = float(cfg.ema_decay)
        with torch.no_grad():
            for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                ema_param.lerp_(param, 1.0 - decay)
            for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                ema_buffer.copy_(buffer)

    raw_steps = max(len(loader) for loader in train_loaders.values())
    steps_per_epoch = min(raw_steps, cfg.max_steps_per_epoch) if cfg.max_steps_per_epoch else raw_steps
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, steps_per_epoch)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    eval_model = ema_model if ema_model is not None else model

    # Safeguard 5: Independent per-domain tracking & checkpointing
    best_scores = {ds: -float("inf") for ds in cfg.datasets}
    best_epochs = {ds: 0 for ds in cfg.datasets}
    best_states = {ds: copy.deepcopy(eval_model.state_dict()) for ds in cfg.datasets}
    no_improve = {ds: 0 for ds in cfg.datasets}
    converged = {ds: False for ds in cfg.datasets}
    histories: Dict[str, List[Dict[str, float]]] = {ds: [] for ds in cfg.datasets}
    pcgrad_history: List[Dict[str, float]] = []

    train_iters = {ds: _infinite_loader(loader) for ds, loader in train_loaders.items()}

    if verbose:
        print(
            f"\n>>> Joint Multi-Source Training [{', '.join(cfg.datasets)} | {cfg.run_name}] on {device} "
            f"(params={sum(p.numel() for p in model.parameters()):,}, steps/ep={steps_per_epoch}, "
            f"PCGrad={cfg.use_pcgrad}, domain_heads={cfg.use_domain_heads}, domain_emb={cfg.use_domain_emb})"
        )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sums = {ds: 0.0 for ds in cfg.datasets}
        step_counts = {ds: 0 for ds in cfg.datasets}
        ep_conflicts = 0
        ep_pairs = 0

        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            active_losses: List[torch.Tensor] = []

            for ds in cfg.datasets:
                if cfg.freeze_converged_domain_loss and converged[ds]:
                    continue
                weight = float(cfg.domain_loss_weights.get(ds, 1.0))
                if weight <= 0.0:
                    continue

                batch = {k: v.to(device) for k, v in next(train_iters[ds]).items()}
                logits = model(batch)
                mask = batch["eval_mask"]
                if not mask.any():
                    continue

                raw_bce = F.binary_cross_entropy_with_logits(logits[mask], batch["score"][mask])
                active_losses.append(raw_bce * weight)

                n_tok = int(mask.sum().item())
                loss_sums[ds] += float(raw_bce.item()) * n_tok
                step_counts[ds] += n_tok

            if not active_losses:
                break

            c_cnt, p_cnt = _pcgrad_step_backward(model, active_losses, use_pcgrad=cfg.use_pcgrad, rng=rng)
            ep_conflicts += c_cnt
            ep_pairs += p_cnt

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            _update_ema()

        conflict_rate = float(ep_conflicts / ep_pairs) if ep_pairs > 0 else 0.0
        pcgrad_history.append({"epoch": epoch, "conflict_rate": conflict_rate, "conflicts": ep_conflicts, "pairs": ep_pairs})

        log_parts = []
        for ds in cfg.datasets:
            train_bce = loss_sums[ds] / max(1, step_counts[ds]) if step_counts[ds] > 0 else float("nan")
            val_m = evaluate_model(eval_model, eval_loaders[ds]["val"], device)
            histories[ds].append(
                {
                    "epoch": epoch,
                    "train_bce": train_bce,
                    "val_bce": val_m["bce"],
                    "val_auc": val_m["auc"],
                    "pcgrad_conflict_rate": conflict_rate,
                }
            )

            metric_name = cfg.early_stop_metrics.get(ds, "val_bce")
            score = _compute_early_stop_score(val_m, metric_name)
            improved = (not converged[ds]) and (score > best_scores[ds] + 1e-4)
            if improved:
                best_scores[ds] = score
                best_epochs[ds] = epoch
                best_states[ds] = copy.deepcopy(eval_model.state_dict())
                no_improve[ds] = 0
            elif not converged[ds]:
                no_improve[ds] += 1
                if no_improve[ds] >= cfg.patiences.get(ds, 8):
                    converged[ds] = True

            mark = "*" if improved else ("C" if converged[ds] else " ")
            log_parts.append(f"{ds}{mark}(bce={val_m['bce']:.4f},auc={val_m['auc']:.4f})")

        if verbose:
            print(f"  Epoch {epoch:02d}/{cfg.epochs:02d} | {' | '.join(log_parts)} | pcgrad_conflict={conflict_rate:.2%}")

        if all(converged.values()):
            if verbose:
                print(f"  All domains converged at epoch {epoch} (best epochs={best_epochs})")
            break

    # Safeguard 5: Restore each domain's own best checkpoint, fit its own temperature, and save compatible artifacts
    per_domain_results: Dict[str, Dict[str, object]] = {}
    for ds in cfg.datasets:
        eval_model.load_state_dict(best_states[ds])
        temp = fit_temperature_scaler(eval_model, eval_loaders[ds]["val"], device)
        final_m = {sp: evaluate_model(eval_model, loader, device) for sp, loader in eval_loaders[ds].items()}
        cal_m = {
            sp: evaluate_model(eval_model, loader, device, temperature=temp)
            for sp, loader in eval_loaders[ds].items()
        }

        ds_out_dir = root / "artifacts" / ds / cfg.run_name
        ds_out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_states[ds], ds_out_dir / "best_model.pt")
        per_domain_stats[ds].save(ds_out_dir / "stats.json")
        (ds_out_dir / "model_config.json").write_text(json.dumps(asdict(model_cfg), indent=2), encoding="utf-8")
        (ds_out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        (ds_out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "best_epoch": best_epochs[ds],
                    "metrics": final_m,
                    "calibrated_metrics": cal_m,
                    "temperature": temp,
                    "history": histories[ds],
                    "pcgrad_history": pcgrad_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        per_domain_results[ds] = {
            "dataset": ds,
            "run_name": cfg.run_name,
            "best_epoch": best_epochs[ds],
            "metrics": final_m,
            "calibrated_metrics": cal_m,
            "temperature": temp,
            "history": histories[ds],
            "artifact_dir": str(ds_out_dir),
        }

    joint_dir = root / "artifacts" / "joint" / cfg.run_name
    joint_dir.mkdir(parents=True, exist_ok=True)
    joint_payload = {
        "datasets": list(cfg.datasets),
        "run_name": cfg.run_name,
        "best_epochs": best_epochs,
        "pcgrad_history": pcgrad_history,
        "per_domain": per_domain_results,
        "artifact_dir": str(joint_dir),
    }
    (joint_dir / "joint_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (joint_dir / "joint_metrics.json").write_text(json.dumps(joint_payload, indent=2), encoding="utf-8")

    return joint_payload
