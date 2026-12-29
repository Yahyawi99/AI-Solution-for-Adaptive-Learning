from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from adapters.schema import CanonicalEvent, load_events_jsonl
from embeddings.cache import EmbeddingCache

NUM_AUX_FEATURES: int = 4   # (log1p(attempt_count), log_duration_sec, log_hint_count, used_any_hint)
CAUSAL_HIST_DIM: int = 4    # (log1p(prior_cnt), log1p(gap_steps), has_seen_before, smoothed_prior_acc)
MAX_DT_HOURS: float = 24.0 * 30.0  # Cap physical elapsed time between steps at 30 days (720 hours)


def _scoped_concept_key(e: CanonicalEvent) -> str:
    """Ensure concept IDs are uniquely namespaced by LMS source."""
    cid = str(e.concept_id).strip()
    prefix = f"{e.source}:"
    return cid if cid.startswith(prefix) else f"{prefix}{cid}"


def _scoped_item_key(e: CanonicalEvent) -> Optional[str]:
    """
    Extract optional item/problem ID from CanonicalEvent.meta (e.g. ASSISTments problem_id).
    Used strictly for train-only metadata vocabularies (never fed to the neural model).
    """
    meta = e.meta or {}
    pid = meta.get("problem_id")
    if pid is None or str(pid).strip() == "" or str(pid).strip().lower() == "nan":
        pid = meta.get("item_id")
    if pid is None or str(pid).strip() == "" or str(pid).strip().lower() == "nan":
        return None
    pid_s = str(pid).strip()
    prefix = f"{e.source}:item:"
    return pid_s if pid_s.startswith(prefix) else f"{prefix}{pid_s}"


def build_id_vocabs(
    train_events: Sequence[CanonicalEvent],
    min_concept_freq: int = 1,
    min_item_freq: int = 3,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Build deterministic train-only metadata vocabularies with index 0 reserved for <UNK>.
    Kept strictly as metadata (e.g., for Symbolic AI cold-start flagging), never passed
    as neural model inputs.
    """
    concept_counts: Counter[str] = Counter()
    item_counts: Counter[str] = Counter()

    for e in train_events:
        concept_counts[_scoped_concept_key(e)] += 1
        ik = _scoped_item_key(e)
        if ik is not None:
            item_counts[ik] += 1

    concept_keys = sorted(k for k, c in concept_counts.items() if c >= min_concept_freq)
    item_keys = sorted(k for k, c in item_counts.items() if c >= min_item_freq)

    concept_vocab = {k: idx + 1 for idx, k in enumerate(concept_keys)}
    item_vocab = {k: idx + 1 for idx, k in enumerate(item_keys)}
    return concept_vocab, item_vocab


class AuxNormalizer:
    """
    Train-only normalizer for the 4 universal behavioral features and causal log_delta_t.
    - Index 0 (attempt_count): applies log1p before z-scoring (matches schema.py contract).
    - Index 1 (log_duration_sec): z-scored.
    - Index 2 (log_hint_count): z-scored.
    - Index 3 (used_any_hint): kept raw binary (mean=0.0, std=1.0).
    - Masked entries (aux_mask == 0) output strictly 0.0.
    - Standardized outputs are clipped to [-6.0, 6.0] for cross-LMS stability.
    """

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        dt_mean: float = 0.0,
        dt_std: float = 1.0,
        clip_value: float = 6.0,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.dt_mean = float(dt_mean)
        self.dt_std = float(dt_std) if abs(float(dt_std)) >= 1e-6 else 1.0
        self.clip_value = float(clip_value)

    @staticmethod
    def _prep_raw_value(idx: int, val: float) -> float:
        v = float(val)
        if not math.isfinite(v):
            return 0.0
        if idx == 0:
            return math.log1p(max(0.0, v))
        return v

    @classmethod
    def fit(cls, events: Sequence[CanonicalEvent], clip_value: float = 6.0) -> "AuxNormalizer":
        vals: List[List[float]] = [[] for _ in range(NUM_AUX_FEATURES)]
        by_student: Dict[str, List[CanonicalEvent]] = defaultdict(list)

        for e in events:
            by_student[e.student_id].append(e)
            for i in range(NUM_AUX_FEATURES):
                if e.aux_mask[i] > 0:
                    vals[i].append(cls._prep_raw_value(i, e.aux[i]))

        mean = np.zeros(NUM_AUX_FEATURES, dtype=np.float32)
        std = np.ones(NUM_AUX_FEATURES, dtype=np.float32)
        for i in range(NUM_AUX_FEATURES):
            if i == 3:
                mean[i] = 0.0
                std[i] = 1.0
                continue
            if vals[i]:
                arr = np.asarray(vals[i], dtype=np.float64)
                m = float(arr.mean())
                s = float(arr.std())
                mean[i] = m
                std[i] = s if s >= 1e-6 else 1.0

        dt_vals: List[float] = []
        for seq in by_student.values():
            if len(seq) < 2:
                continue
            seq_sorted = sorted(seq, key=lambda ev: ev.timestamp)
            for t in range(1, len(seq_sorted)):
                dt = max(0.0, float(seq_sorted[t].timestamp - seq_sorted[t - 1].timestamp))
                if math.isfinite(dt):
                    dt_vals.append(math.log1p(dt))

        if dt_vals:
            dt_arr = np.asarray(dt_vals, dtype=np.float64)
            dt_mean = float(dt_arr.mean())
            dt_std = float(dt_arr.std())
            dt_std = dt_std if dt_std >= 1e-6 else 1.0
        else:
            dt_mean, dt_std = 0.0, 1.0

        return cls(mean=mean, std=std, dt_mean=dt_mean, dt_std=dt_std, clip_value=clip_value)

    def transform(self, aux: Sequence[float], aux_mask: Sequence[int]) -> np.ndarray:
        out = np.zeros(NUM_AUX_FEATURES, dtype=np.float32)
        for i in range(NUM_AUX_FEATURES):
            if aux_mask[i] <= 0:
                out[i] = 0.0
                continue
            v = self._prep_raw_value(i, aux[i])
            if i == 3:
                out[i] = float(np.clip(v, 0.0, 1.0))
            else:
                z = (v - float(self.mean[i])) / float(self.std[i])
                out[i] = float(np.clip(z, -self.clip_value, self.clip_value))
        return out

    def transform_dt(self, raw_log_dt: float) -> float:
        if not math.isfinite(raw_log_dt):
            return 0.0
        z = (float(raw_log_dt) - self.dt_mean) / self.dt_std
        return float(np.clip(z, -self.clip_value, self.clip_value))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "dt_mean": float(self.dt_mean),
            "dt_std": float(self.dt_std),
            "clip_value": float(self.clip_value),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AuxNormalizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
            dt_mean=float(d.get("dt_mean", 0.0)),
            dt_std=float(d.get("dt_std", 1.0)),
            clip_value=float(d.get("clip_value", 6.0)),
        )


def _compute_causal_concept_history(seq: Sequence[CanonicalEvent]) -> np.ndarray:
    """
    Compute 4 strictly causal per-concept history features at each step t:
      0: log1p(prior_attempts_on_same_concept_text)
      1: log1p(steps_since_last_seen_same_concept_text)   (0.0 if unseen)
      2: has_seen_concept_before                          (0.0 or 1.0)
      3: Laplace-smoothed prior accuracy                  (0.5 if unseen)
    """
    n = len(seq)
    hist = np.zeros((n, CAUSAL_HIST_DIM), dtype=np.float32)
    counts: Dict[str, int] = {}
    correct_sums: Dict[str, float] = {}
    last_step: Dict[str, int] = {}

    for t, e in enumerate(seq):
        key = e.concept_text.strip().lower()
        cnt = counts.get(key, 0)
        if cnt > 0:
            hist[t, 0] = math.log1p(cnt)
            hist[t, 1] = math.log1p(max(0, t - last_step[key]))
            hist[t, 2] = 1.0
            hist[t, 3] = (correct_sums[key] + 1.0) / (cnt + 2.0)
        else:
            hist[t, 0] = 0.0
            hist[t, 1] = 0.0
            hist[t, 2] = 0.0
            hist[t, 3] = 0.5

        counts[key] = cnt + 1
        correct_sums[key] = correct_sums.get(key, 0.0) + float(e.score)
        last_step[key] = t

    return hist


class KTSequenceDataset(Dataset):
    """
    Pure-semantic windowed Knowledge Tracing dataset (100% ID-free tensors, v5).
    Emits:
      - `q_emb`: frozen unit-norm semantic concept embeddings
      - `y`, `aux`, `aux_mask`, `hist_feats`, `pad_mask`, `eval_mask`
      - `log_delta_t`: standardized log1p(dt_sec) for temporal MLP features
      - `dt_hours`: raw physical elapsed time in hours (capped at 30 days) for
        physically true, domain-invariant continuous forgetting decay
    Keeps `concept_vocab` and `item_vocab` strictly as lightweight read-only metadata.
    """

    SOURCE_TO_IDX: Dict[str, int] = {
        "assistments": 0,
        "junyi": 1,
        "uh2c": 2,
    }

    def __init__(
        self,
        windows: List[Dict[str, Any]],
        emb_matrix: np.ndarray,
        max_len: int,
        concept_vocab: Optional[Dict[str, int]] = None,
        item_vocab: Optional[Dict[str, int]] = None,
    ) -> None:
        self.windows = windows
        self.emb_matrix = np.asarray(emb_matrix, dtype=np.float32)
        self.max_len = int(max_len)
        self.emb_dim = int(self.emb_matrix.shape[1]) if self.emb_matrix.ndim == 2 else 384
        self.concept_vocab = dict(concept_vocab) if concept_vocab is not None else {}
        self.item_vocab = dict(item_vocab) if item_vocab is not None else {}
        self.has_dt_hours = bool(windows and ("dt_hours" in windows[0]))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        w = self.windows[idx]
        L = self.max_len
        seq_len = len(w["emb_idx"])

        q_emb = np.zeros((L, self.emb_dim), dtype=np.float32)
        y = np.zeros(L, dtype=np.float32)
        aux = np.zeros((L, NUM_AUX_FEATURES), dtype=np.float32)
        aux_mask = np.zeros((L, NUM_AUX_FEATURES), dtype=np.float32)
        hist_feats = np.zeros((L, CAUSAL_HIST_DIM), dtype=np.float32)
        log_dt = np.zeros(L, dtype=np.float32)
        pad_mask = np.zeros(L, dtype=np.float32)
        eval_mask = np.zeros(L, dtype=np.float32)

        q_emb[:seq_len] = self.emb_matrix[w["emb_idx"]]
        y[:seq_len] = w["y"]
        aux[:seq_len] = w["aux"]
        aux_mask[:seq_len] = w["aux_mask"]
        hist_feats[:seq_len] = w["hist_feats"]
        if "log_delta_t" in w:
            log_dt[:seq_len] = w["log_delta_t"]
        pad_mask[:seq_len] = 1.0
        eval_mask[:seq_len] = w["eval_mask"]

        item: Dict[str, torch.Tensor] = {
            "q_emb": torch.from_numpy(q_emb),
            "y": torch.from_numpy(y),
            "aux": torch.from_numpy(aux),
            "aux_mask": torch.from_numpy(aux_mask),
            "hist_feats": torch.from_numpy(hist_feats),
            "log_delta_t": torch.from_numpy(log_dt),
            "pad_mask": torch.from_numpy(pad_mask),
            "eval_mask": torch.from_numpy(eval_mask),
            "source_idx": torch.tensor(int(w["source_idx"]), dtype=torch.long),
        }
        if self.has_dt_hours:
            dt_hours = np.zeros(L, dtype=np.float32)
            if "dt_hours" in w:
                dt_hours[:seq_len] = w["dt_hours"]
            item["dt_hours"] = torch.from_numpy(dt_hours)
        return item

    def summary(self) -> Dict[str, Any]:
        eval_steps = 0
        eval_pos = 0.0
        by_src: Dict[int, int] = defaultdict(int)

        for w in self.windows:
            m = np.asarray(w["eval_mask"]) > 0.5
            cnt = int(m.sum())
            eval_steps += cnt
            if cnt > 0:
                eval_pos += float(np.asarray(w["y"])[m].sum())
            by_src[int(w["source_idx"])] += 1

        return {
            "num_windows": len(self.windows),
            "eval_steps": eval_steps,
            "eval_pos_rate": round(eval_pos / eval_steps, 4) if eval_steps > 0 else 0.0,
            "windows_by_source_idx": dict(sorted(by_src.items())),
            "has_dt_hours": self.has_dt_hours,
        }


def build_sequence_dataset(
    events: Sequence[CanonicalEvent],
    emb_cache: EmbeddingCache,
    normalizer: AuxNormalizer,
    max_len: int = 200,
    stride: int = 100,
    is_train: bool = True,
    target_concept_ids: Optional[Set[str]] = None,
    min_eval_steps_in_window: int = 1,
    concept_vocab: Optional[Dict[str, int]] = None,
    item_vocab: Optional[Dict[str, int]] = None,
) -> KTSequenceDataset:
    """
    Convert canonical events into a pure-semantic windowed KTSequenceDataset (v5).
    Stores both standardized `log_delta_t` and physical elapsed hours `dt_hours`
    (capped at 30 days) for domain-invariant forgetting decay.
    """
    text_to_idx: Dict[str, int] = {}
    emb_rows: List[np.ndarray] = []

    by_student: Dict[str, List[CanonicalEvent]] = defaultdict(list)
    for e in events:
        by_student[e.student_id].append(e)

    windows: List[Dict[str, Any]] = []
    source_map = dict(KTSequenceDataset.SOURCE_TO_IDX)

    for sid in sorted(by_student.keys()):
        seq = sorted(by_student[sid], key=lambda ev: ev.timestamp)
        n = len(seq)
        if n < 2 and target_concept_ids is None:
            continue

        emb_idx_arr = np.empty(n, dtype=np.int32)
        y_arr = np.empty(n, dtype=np.float32)
        aux_arr = np.empty((n, NUM_AUX_FEATURES), dtype=np.float32)
        aux_mask_arr = np.empty((n, NUM_AUX_FEATURES), dtype=np.float32)
        log_dt_arr = np.zeros(n, dtype=np.float32)
        dt_hours_arr = np.zeros(n, dtype=np.float32)
        target_arr = np.ones(n, dtype=np.float32)

        for t, e in enumerate(seq):
            norm_t = e.concept_text.strip().lower()
            if norm_t not in text_to_idx:
                text_to_idx[norm_t] = len(emb_rows)
                emb_rows.append(emb_cache.get_vector(e.concept_text))
            emb_idx_arr[t] = text_to_idx[norm_t]
            y_arr[t] = float(e.score)
            aux_arr[t] = normalizer.transform(e.aux, e.aux_mask)
            aux_mask_arr[t] = np.asarray(e.aux_mask, dtype=np.float32)

            if t > 0:
                dt = max(0.0, float(e.timestamp - seq[t - 1].timestamp))
                if math.isfinite(dt):
                    raw_log_dt = math.log1p(dt)
                    log_dt_arr[t] = normalizer.transform_dt(raw_log_dt)
                    dt_hours_arr[t] = min(dt / 3600.0, MAX_DT_HOURS)

            if target_concept_ids is not None:
                target_arr[t] = 1.0 if (e.concept_id in target_concept_ids) else 0.0

        hist_arr = _compute_causal_concept_history(seq)
        src_name = seq[0].source
        src_idx = source_map.get(src_name, len(source_map))

        # Step 0 has zero student history; exclude from loss/eval
        target_arr[0] = 0.0

        start = 0
        prev_end = 0
        while start < n:
            end = min(start + max_len, n)
            w_eval = target_arr[start:end].copy()

            if not is_train and prev_end > start:
                overlap = prev_end - start
                w_eval[:overlap] = 0.0

            if int(w_eval.sum()) >= min_eval_steps_in_window:
                w_dt_hours = dt_hours_arr[start:end].copy()
                # Window-local t=0 has no prior step inside the window
                w_dt_hours[0] = 0.0
                windows.append(
                    {
                        "emb_idx": emb_idx_arr[start:end],
                        "y": y_arr[start:end],
                        "aux": aux_arr[start:end],
                        "aux_mask": aux_mask_arr[start:end],
                        "hist_feats": hist_arr[start:end],
                        "log_delta_t": log_dt_arr[start:end],
                        "dt_hours": w_dt_hours,
                        "eval_mask": w_eval,
                        "source_idx": src_idx,
                    }
                )

            if end >= n:
                break
            prev_end = end
            start += stride

    emb_matrix = (
        np.stack(emb_rows, axis=0).astype(np.float32)
        if emb_rows
        else np.zeros((0, emb_cache.dim), dtype=np.float32)
    )
    return KTSequenceDataset(
        windows=windows,
        emb_matrix=emb_matrix,
        max_len=max_len,
        concept_vocab=concept_vocab,
        item_vocab=item_vocab,
    )


def make_balanced_dataloader(
    dataset: KTSequenceDataset,
    batch_size: int = 64,
    shuffle: bool = True,
    balance_sources: bool = False,
    balance_power: float = 0.5,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """
    Build a DataLoader. When `balance_sources=True` (joint multi-LMS training),
    uses softened inverse-frequency sampling `weight = count ** (-balance_power)`:
      - `balance_power = 0.5` (default, N^-0.5): boosts smaller platforms without
        harshly oversampling them or starving larger platforms.
      - `balance_power = 1.0` (N^-1.0): strict 50/50 parity.
      - `balance_power = 0.0`: natural proportional sampling.
    """
    if balance_sources and balance_power > 0.0 and len(dataset) > 0:
        src_counts: Dict[int, int] = defaultdict(int)
        for w in dataset.windows:
            src_counts[int(w["source_idx"])] += 1
        if len(src_counts) > 1:
            weights = [
                float(src_counts[int(w["source_idx"])]) ** (-float(balance_power))
                for w in dataset.windows
            ]
            sampler = WeightedRandomSampler(
                weights=torch.DoubleTensor(weights),
                num_samples=len(dataset),
                replacement=True,
            )
            return DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def save_dataset_bundle(
    out_path: str | Path,
    splits: Dict[str, KTSequenceDataset],
    normalizer: AuxNormalizer,
    meta: Dict[str, Any],
    concept_vocab: Optional[Dict[str, int]] = None,
    item_vocab: Optional[Dict[str, int]] = None,
) -> Path:
    """Serialize prebuilt pure-semantic KTSequenceDatasets, AuxNormalizer, and metadata vocabs."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bundle_version": 5,
        "meta": meta,
        "normalizer": normalizer.to_dict(),
        "concept_vocab": concept_vocab or {},
        "item_vocab": item_vocab or {},
        "splits": {
            name: {
                "windows": ds.windows,
                "emb_matrix": ds.emb_matrix,
                "max_len": ds.max_len,
            }
            for name, ds in splits.items()
        },
    }
    torch.save(payload, path)
    return path


def load_dataset_bundle(
    bundle_path: str | Path,
) -> Tuple[Dict[str, KTSequenceDataset], AuxNormalizer, Dict[str, Any]]:
    """
    Load prebuilt KTSequenceDatasets + AuxNormalizer.
    Backward compatible with v4 and older bundles (missing `dt_hours` falls back
    gracefully in `DomainAgnosticSemanticAKT`).
    """
    payload = torch.load(Path(bundle_path), map_location="cpu", weights_only=False)
    normalizer = AuxNormalizer.from_dict(payload["normalizer"])
    concept_vocab = dict(payload.get("concept_vocab", {}))
    item_vocab = dict(payload.get("item_vocab", {}))

    splits = {
        name: KTSequenceDataset(
            windows=spec["windows"],
            emb_matrix=spec["emb_matrix"],
            max_len=int(spec["max_len"]),
            concept_vocab=concept_vocab,
            item_vocab=item_vocab,
        )
        for name, spec in payload["splits"].items()
    }
    meta = dict(payload.get("meta", {}))
    meta.setdefault("bundle_version", int(payload.get("bundle_version", 4)))
    meta.setdefault("concept_vocab", concept_vocab)
    meta.setdefault("item_vocab", item_vocab)
    return splits, normalizer, meta


def build_and_save_bundle(
    dataset_names: Sequence[str],
    splits_root: str | Path,
    emb_dir: str | Path,
    out_path: str | Path,
    emb_name: Optional[str] = None,
    max_len: int = 200,
    train_stride: int = 100,
    eval_stride: int = 100,
    min_concept_freq: int = 1,
    min_item_freq: int = 3,
) -> Tuple[Dict[str, KTSequenceDataset], AuxNormalizer, Dict[str, Any]]:
    """
    End-to-end builder for single-LMS ("assistments" or "junyi") or joint
    (["assistments", "junyi"]) pure-semantic v5 training bundles.
    """
    splits_root = Path(splits_root)
    emb_dir = Path(emb_dir)
    names = list(dataset_names)
    cache_name = emb_name or (names[0] if len(names) == 1 else "joint")
    emb_cache = EmbeddingCache.load(emb_dir, name=cache_name)

    raw_splits: Dict[str, List[CanonicalEvent]] = {
        "train": [],
        "val": [],
        "test_seen": [],
        "test_cold_context": [],
    }
    cold_concepts: Set[str] = set()

    for ds in names:
        ds_dir = splits_root / ds
        for split_name in raw_splits:
            raw_splits[split_name].extend(load_events_jsonl(ds_dir / f"{split_name}.jsonl"))
        cold_json = ds_dir / "cold_concepts.json"
        if cold_json.exists():
            cold_concepts.update(json.loads(cold_json.read_text(encoding="utf-8")))

    # Fit normalizer and metadata vocabs strictly on train split only (zero leakage)
    normalizer = AuxNormalizer.fit(raw_splits["train"])
    concept_vocab, item_vocab = build_id_vocabs(
        raw_splits["train"],
        min_concept_freq=min_concept_freq,
        min_item_freq=min_item_freq,
    )

    built: Dict[str, KTSequenceDataset] = {
        "train": build_sequence_dataset(
            raw_splits["train"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=train_stride,
            is_train=True,
            concept_vocab=concept_vocab,
            item_vocab=item_vocab,
        ),
        "val": build_sequence_dataset(
            raw_splits["val"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
            concept_vocab=concept_vocab,
            item_vocab=item_vocab,
        ),
        "test_seen": build_sequence_dataset(
            raw_splits["test_seen"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
            concept_vocab=concept_vocab,
            item_vocab=item_vocab,
        ),
        "test_cold": build_sequence_dataset(
            raw_splits["test_cold_context"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
            target_concept_ids=cold_concepts,
            concept_vocab=concept_vocab,
            item_vocab=item_vocab,
        ),
    }

    meta = {
        "bundle_version": 5,
        "datasets": names,
        "cache_name": cache_name,
        "max_len": max_len,
        "train_stride": train_stride,
        "eval_stride": eval_stride,
        "num_cold_concepts": len(cold_concepts),
        "num_train_concepts": len(concept_vocab),
        "num_train_items": len(item_vocab),
        "split_summaries": {k: v.summary() for k, v in built.items()},
    }
    save_dataset_bundle(
        out_path,
        built,
        normalizer,
        meta,
        concept_vocab=concept_vocab,
        item_vocab=item_vocab,
    )
    return built, normalizer, meta