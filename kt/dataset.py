
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from adapters.schema import (
    AUX_FEATURE_NAMES,
    STRUCT_FEATURE_NAMES,
    CanonicalEvent,
    load_events_jsonl,
)
from embeddings.cache import EmbeddingCache

PAD_IDX = 0
UNK_IDX = 1
GRAN_TO_IDX: Dict[str, int] = {"item": 0, "quiz": 1, "section": 2}


@dataclass
class DatasetStats:
    """Train-fitted vocabulary and feature standardization stats."""
    concept_to_idx: Dict[str, int]
    aux_mean: List[float]
    aux_std: List[float]
    struct_mean: List[float]
    struct_std: List[float]
    log_delta_mean: float = 0.0
    log_delta_std: float = 1.0

    @property
    def num_concepts(self) -> int:
        return len(self.concept_to_idx) + 2  # +PAD, +UNK

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "DatasetStats":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _transform_aux_raw(aux: Tuple[float, ...]) -> np.ndarray:
    """Apply log1p to attempt_count (index 0) to tame heavy-tailed retries."""
    arr = np.asarray(aux, dtype=np.float32).copy()
    if arr.size > 0:
        arr[0] = math.log1p(max(0.0, float(arr[0])))
    return arr


def _train_log_time_gaps(events: List[CanonicalEvent]) -> np.ndarray:
    by_student: Dict[str, List[CanonicalEvent]] = {}
    for event in events:
        by_student.setdefault(event.student_id, []).append(event)
    gaps = []
    for sequence in by_student.values():
        ordered = sorted(sequence, key=lambda event: event.timestamp)
        gaps.extend(
            math.log1p(max(0.0, float(current.timestamp - previous.timestamp)))
            for previous, current in zip(ordered, ordered[1:])
        )
    return np.asarray(gaps, dtype=np.float32)


def fit_train_stats(train_events: List[CanonicalEvent]) -> DatasetStats:
    """Fit concept vocabulary and per-feature z-score stats strictly on train."""
    seen_concepts = sorted({e.concept_id for e in train_events})
    concept_to_idx = {cid: i + 2 for i, cid in enumerate(seen_concepts)}

    aux_dim = len(AUX_FEATURE_NAMES)
    struct_dim = len(STRUCT_FEATURE_NAMES)

    aux_vals = np.stack([_transform_aux_raw(e.aux) for e in train_events], axis=0)
    aux_masks = np.asarray([e.aux_mask for e in train_events], dtype=bool)

    struct_vals = np.asarray([e.struct for e in train_events], dtype=np.float32)
    struct_masks = np.asarray([e.struct_mask for e in train_events], dtype=bool)

    def _masked_mean_std(vals: np.ndarray, masks: np.ndarray, dim: int) -> Tuple[List[float], List[float]]:
        means, stds = [], []
        for j in range(dim):
            obs = vals[masks[:, j], j]
            if obs.size > 0:
                m = float(obs.mean())
                s = float(obs.std())
                means.append(m)
                stds.append(s if s >= 1e-6 else 1.0)
            else:
                means.append(0.0)
                stds.append(1.0)
        return means, stds

    aux_mean, aux_std = _masked_mean_std(aux_vals, aux_masks, aux_dim)
    struct_mean, struct_std = _masked_mean_std(struct_vals, struct_masks, struct_dim)
    time_gaps = _train_log_time_gaps(train_events)
    log_delta_mean = float(time_gaps.mean()) if time_gaps.size else 0.0
    log_delta_std = float(time_gaps.std()) if time_gaps.size and time_gaps.std() >= 1e-6 else 1.0

    return DatasetStats(
        concept_to_idx=concept_to_idx,
        aux_mean=aux_mean,
        aux_std=aux_std,
        struct_mean=struct_mean,
        struct_std=struct_std,
        log_delta_mean=log_delta_mean,
        log_delta_std=log_delta_std,
    )


class KTSequenceDataset(Dataset):
    """
    Converts CanonicalEvents into fixed-length padded student windows for AKT.
    Performs O(1) lookup against EmbeddingCache and builds leak-free eval masks.
    """

    def __init__(
        self,
        events: List[CanonicalEvent],
        stats: DatasetStats,
        emb_cache: EmbeddingCache,
        max_len: int = 200,
        cold_concepts: Optional[Set[str]] = None,
        eval_cold_only: bool = False,
        stride: Optional[int] = None,
        mask_overlap_prefix: bool = False,
    ) -> None:
        self.stats = stats
        self.emb_cache = emb_cache
        self.max_len = max_len
        self.stride = max_len if stride is None else stride
        if not 1 <= self.stride <= max_len:
            raise ValueError("stride must be between 1 and max_len")
        self.mask_overlap_prefix = mask_overlap_prefix
        self.emb_dim = emb_cache.dim
        self.aux_dim = len(AUX_FEATURE_NAMES)
        self.struct_dim = len(STRUCT_FEATURE_NAMES)
        self.cold_concepts = cold_concepts or set()
        self.eval_cold_only = eval_cold_only

        self._aux_mean = np.asarray(stats.aux_mean, dtype=np.float32)
        self._aux_std = np.asarray(stats.aux_std, dtype=np.float32)
        self._struct_mean = np.asarray(stats.struct_mean, dtype=np.float32)
        self._struct_std = np.asarray(stats.struct_std, dtype=np.float32)
        self._log_delta_mean = float(stats.log_delta_mean)
        self._log_delta_std = float(stats.log_delta_std)

        # Group by student, sort chronologically, slice into max_len windows
        by_student: Dict[str, List[CanonicalEvent]] = {}
        for e in events:
            by_student.setdefault(e.student_id, []).append(e)

        self.windows: List[List[CanonicalEvent]] = []
        self.window_deltas: List[List[float]] = []
        self.window_starts: List[int] = []
        for sid in sorted(by_student.keys()):
            seq = sorted(by_student[sid], key=lambda x: x.timestamp)
            deltas = [0.0] + [
                math.log1p(max(0.0, float(current.timestamp - previous.timestamp)))
                for previous, current in zip(seq, seq[1:])
            ] if seq else []
            for start in range(0, len(seq), self.stride):
                chunk = seq[start : start + max_len]
                if len(chunk) < 2:
                    continue
                prefix_len = max_len - self.stride if mask_overlap_prefix and start > 0 else 0
                if eval_cold_only:
                    if not any(
                        e.concept_id in self.cold_concepts
                        for local_idx, e in enumerate(chunk[1:], start=1)
                        if local_idx >= prefix_len
                    ):
                        continue
                self.windows.append(chunk)
                self.window_deltas.append(deltas[start : start + len(chunk)])
                self.window_starts.append(start)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        chunk = self.windows[idx]
        raw_deltas = self.window_deltas[idx]
        window_start = self.window_starts[idx]
        L = self.max_len
        n = len(chunk)

        concept_idx = np.full(L, PAD_IDX, dtype=np.int64)
        text_emb = np.zeros((L, self.emb_dim), dtype=np.float32)
        has_text = np.zeros(L, dtype=np.float32)
        gran_idx = np.zeros(L, dtype=np.int64)

        aux = np.zeros((L, self.aux_dim), dtype=np.float32)
        aux_mask = np.zeros((L, self.aux_dim), dtype=np.float32)
        struct = np.zeros((L, self.struct_dim), dtype=np.float32)
        struct_mask = np.zeros((L, self.struct_dim), dtype=np.float32)
        log_delta_t = np.zeros(L, dtype=np.float32)

        score = np.zeros(L, dtype=np.float32)
        passed = np.zeros(L, dtype=np.float32)
        valid_mask = np.zeros(L, dtype=bool)
        eval_mask = np.zeros(L, dtype=bool)

        for t, e in enumerate(chunk):
            concept_idx[t] = self.stats.concept_to_idx.get(e.concept_id, UNK_IDX)
            vec, h_txt = self.emb_cache.get(e.concept_text, e.has_text)
            text_emb[t] = vec
            has_text[t] = h_txt
            gran_idx[t] = GRAN_TO_IDX[e.granularity]

            a_raw = _transform_aux_raw(e.aux)
            a_m = np.asarray(e.aux_mask, dtype=np.float32)
            aux[t] = np.clip((a_raw - self._aux_mean) / self._aux_std, -5.0, 5.0) * a_m
            aux_mask[t] = a_m

            s_raw = np.asarray(e.struct, dtype=np.float32)
            s_m = np.asarray(e.struct_mask, dtype=np.float32)
            struct[t] = np.clip((s_raw - self._struct_mean) / self._struct_std, -5.0, 5.0) * s_m
            struct_mask[t] = s_m
            log_delta_t[t] = np.clip(
                (raw_deltas[t] - self._log_delta_mean) / self._log_delta_std,
                -5.0,
                5.0,
            )

            score[t] = float(e.score)
            passed[t] = float(e.passed)
            valid_mask[t] = True

            if t > 0:
                is_target = e.concept_id in self.cold_concepts if self.eval_cold_only else True
                is_overlap_prefix = (
                    self.mask_overlap_prefix
                    and window_start > 0
                    and t < self.max_len - self.stride
                )
                eval_mask[t] = is_target and not is_overlap_prefix

        return {
            "concept_idx": torch.from_numpy(concept_idx),
            "text_emb": torch.from_numpy(text_emb),
            "has_text": torch.from_numpy(has_text),
            "gran_idx": torch.from_numpy(gran_idx),
            "aux": torch.from_numpy(aux),
            "aux_mask": torch.from_numpy(aux_mask),
            "struct": torch.from_numpy(struct),
            "struct_mask": torch.from_numpy(struct_mask),
            "log_delta_t": torch.from_numpy(log_delta_t),
            "score": torch.from_numpy(score),
            "passed": torch.from_numpy(passed),
            "valid_mask": torch.from_numpy(valid_mask),
            "eval_mask": torch.from_numpy(eval_mask),
        }


def load_dataset_splits(
    root: str | Path,
    dataset_name: str,
    max_len: int = 200,
    stride: Optional[int] = None,
) -> Tuple[Dict[str, KTSequenceDataset], DatasetStats, Set[str]]:
    """Load train/val/test_seen/test_cold_context datasets with shared train stats."""
    root = Path(root)
    split_dir = root / "data" / "processed" / "splits" / dataset_name
    emb_dir = root / "data" / "processed" / "embeddings"

    emb_cache = EmbeddingCache.load(emb_dir, name=dataset_name)
    cold_concepts = set(json.loads((split_dir / "cold_concepts.json").read_text(encoding="utf-8")))

    train_events = load_events_jsonl(split_dir / "train.jsonl")
    stats = fit_train_stats(train_events)

    datasets: Dict[str, KTSequenceDataset] = {
        "train": KTSequenceDataset(train_events, stats, emb_cache, max_len=max_len, stride=stride),
        "val": KTSequenceDataset(load_events_jsonl(split_dir / "val.jsonl"), stats, emb_cache, max_len=max_len, stride=stride, mask_overlap_prefix=True),
        "test_seen": KTSequenceDataset(load_events_jsonl(split_dir / "test_seen.jsonl"), stats, emb_cache, max_len=max_len, stride=stride, mask_overlap_prefix=True),
        "test_cold_context": KTSequenceDataset(
            load_events_jsonl(split_dir / "test_cold_context.jsonl"),
            stats,
            emb_cache,
            max_len=max_len,
            cold_concepts=cold_concepts,
            eval_cold_only=True,
            stride=stride,
            mask_overlap_prefix=True,
        ),
    }
    return datasets, stats, cold_concepts