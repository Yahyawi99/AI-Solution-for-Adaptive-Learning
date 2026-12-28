from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from adapters.schema import AUX_FEATURE_NAMES, CanonicalEvent, load_events_jsonl
from embeddings.cache import EmbeddingCache

NUM_AUX_FEATURES: int = len(AUX_FEATURE_NAMES)  # 4: attempt_count, log_duration_sec, log_hint_count, used_any_hint
# Causal step-level history features visible BEFORE answering step t (zero leakage):
# 0: log1p(prior_attempts_on_same_concept)
# 1: log1p(steps_since_last_same_concept)  (0 if never seen before)
# 2: has_seen_concept_before               (0.0 or 1.0)
# 3: log1p(prior_correct_rate_on_concept)  (smoothed running prior accuracy on same concept, 0.5 if unseen)
CAUSAL_HIST_DIM: int = 4


def _transform_raw_aux(aux: Sequence[float], aux_mask: Sequence[int]) -> np.ndarray:
    """
    Apply log1p to index 0 (attempt_count) while keeping indices 1..3 as stored:
      0: log1p(attempt_count)
      1: log_duration_sec
      2: log_hint_count
      3: used_any_hint
    Unobserved entries are zeroed.
    """
    arr = np.zeros(NUM_AUX_FEATURES, dtype=np.float32)
    for j in range(NUM_AUX_FEATURES):
        if int(aux_mask[j]) == 1:
            val = float(aux[j])
            arr[j] = math.log1p(max(0.0, val)) if j == 0 else val
    return arr


@dataclass
class AuxNormalizer:
    """
    Train-split-only standardization for the 4-dim behavioral aux vector.
    Index 3 (used_any_hint) is kept binary [0, 1] without z-scoring so its
    semantics remain identical across LMSs.
    """

    mean: List[float]
    std: List[float]

    @classmethod
    def fit(cls, events: Iterable[CanonicalEvent]) -> "AuxNormalizer":
        sums = np.zeros(NUM_AUX_FEATURES, dtype=np.float64)
        sq_sums = np.zeros(NUM_AUX_FEATURES, dtype=np.float64)
        counts = np.zeros(NUM_AUX_FEATURES, dtype=np.float64)

        for e in events:
            vals = _transform_raw_aux(e.aux, e.aux_mask)
            for j in range(NUM_AUX_FEATURES):
                if int(e.aux_mask[j]) == 1:
                    sums[j] += float(vals[j])
                    sq_sums[j] += float(vals[j]) ** 2
                    counts[j] += 1.0

        mean = np.zeros(NUM_AUX_FEATURES, dtype=np.float64)
        std = np.ones(NUM_AUX_FEATURES, dtype=np.float64)
        for j in range(NUM_AUX_FEATURES):
            if j == 3:  # keep binary used_any_hint in {0.0, 1.0}
                mean[j] = 0.0
                std[j] = 1.0
            elif counts[j] > 1.0:
                m = sums[j] / counts[j]
                var = max(0.0, (sq_sums[j] / counts[j]) - m * m)
                mean[j] = m
                std[j] = max(math.sqrt(var), 1e-4)
        return cls(mean=[float(x) for x in mean], std=[float(x) for x in std])

    def transform(self, aux: Sequence[float], aux_mask: Sequence[int]) -> np.ndarray:
        raw = _transform_raw_aux(aux, aux_mask)
        out = np.zeros(NUM_AUX_FEATURES, dtype=np.float32)
        for j in range(NUM_AUX_FEATURES):
            if int(aux_mask[j]) == 1:
                out[j] = float(np.clip((raw[j] - self.mean[j]) / self.std[j], -6.0, 6.0))
        return out

    def to_dict(self) -> Dict[str, List[float]]:
        return {"mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, d: Dict[str, List[float]]) -> "AuxNormalizer":
        return cls(mean=[float(x) for x in d["mean"]], std=[float(x) for x in d["std"]])


def _compute_causal_concept_history(events: List[CanonicalEvent]) -> np.ndarray:
    """
    Compute strictly causal (t-only-sees-<t) per-concept history features for a student's
    chronologically ordered event sequence. Uses normalized concept_text (lowercased)
    so it works identically for warm and cold concepts across LMSs.
    """
    n = len(events)
    feats = np.zeros((n, CAUSAL_HIST_DIM), dtype=np.float32)
    prior_cnt: Dict[str, int] = defaultdict(int)
    prior_correct: Dict[str, float] = defaultdict(float)
    last_idx: Dict[str, int] = {}

    for t, e in enumerate(events):
        key = e.concept_text.strip().lower()
        cnt = prior_cnt[key]
        if cnt > 0:
            feats[t, 0] = math.log1p(float(cnt))
            feats[t, 1] = math.log1p(float(t - last_idx[key]))
            feats[t, 2] = 1.0
            # Laplace-smoothed prior accuracy on this concept before step t
            feats[t, 3] = (prior_correct[key] + 0.5) / (float(cnt) + 1.0)
        else:
            feats[t, 0] = 0.0
            feats[t, 1] = 0.0
            feats[t, 2] = 0.0
            feats[t, 3] = 0.5

        # Update AFTER recording features for step t (strict causality)
        prior_cnt[key] = cnt + 1
        prior_correct[key] += float(e.score)
        last_idx[key] = t

    return feats


class KTSequenceDataset(Dataset):
    """
    Domain-agnostic Knowledge Tracing sequence dataset.

    Every window item contains ONLY domain-agnostic tensors:
      - q_emb:       [L, emb_dim]   MiniLM unit-norm concept embedding for step t
      - y:           [L]            Binary correctness label at step t (0.0 / 1.0)
      - aux:         [L, 4]         Standardized behavioral features at step t
      - aux_mask:    [L, 4]         Observation mask for behavioral features at step t
      - hist_feats:  [L, 4]         Strictly causal concept-history features known BEFORE step t
      - pad_mask:    [L]            1.0 for real event, 0.0 for right-padding
      - eval_mask:   [L]            1.0 for steps that should contribute to loss/metrics
      - source_idx:  int            Metadata ONLY (0=assistments, 1=junyi, ...) for post-hoc reporting;
                                    NEVER passed into the model forward pass.

    Note on causality:
      `y[t]`, `aux[t]`, and `aux_mask[t]` belong to the outcome of step t.
      `DomainAgnosticSemanticAKT` shifts `(q_emb, y, aux, aux_mask)` right by 1 step
      internally so predicting `y[t]` only sees outcomes from `0 .. t-1`.
    """

    SOURCE_TO_IDX: Dict[str, int] = {"assistments": 0, "junyi": 1}

    def __init__(
        self,
        windows: List[Dict[str, Any]],
        emb_matrix: np.ndarray,
        max_len: int = 200,
    ) -> None:
        self.windows = windows
        self.emb_matrix = np.asarray(emb_matrix, dtype=np.float32)  # [V_unique_texts, emb_dim]
        self.emb_dim = int(self.emb_matrix.shape[1]) if self.emb_matrix.ndim == 2 else 384
        self.max_len = int(max_len)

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
        pad_mask = np.zeros(L, dtype=np.float32)
        eval_mask = np.zeros(L, dtype=np.float32)

        q_emb[:seq_len] = self.emb_matrix[w["emb_idx"]]
        y[:seq_len] = w["y"]
        aux[:seq_len] = w["aux"]
        aux_mask[:seq_len] = w["aux_mask"]
        hist_feats[:seq_len] = w["hist_feats"]
        pad_mask[:seq_len] = 1.0
        eval_mask[:seq_len] = w["eval_mask"]

        return {
            "q_emb": torch.from_numpy(q_emb),
            "y": torch.from_numpy(y),
            "aux": torch.from_numpy(aux),
            "aux_mask": torch.from_numpy(aux_mask),
            "hist_feats": torch.from_numpy(hist_feats),
            "pad_mask": torch.from_numpy(pad_mask),
            "eval_mask": torch.from_numpy(eval_mask),
            "source_idx": torch.tensor(int(w["source_idx"]), dtype=torch.long),
        }

    def summary(self) -> Dict[str, Any]:
        total_steps = sum(len(w["y"]) for w in self.windows)
        eval_steps = int(sum(float(w["eval_mask"].sum()) for w in self.windows))
        pos_eval = float(sum(float((w["y"] * w["eval_mask"]).sum()) for w in self.windows))
        by_src: Dict[int, int] = defaultdict(int)
        for w in self.windows:
            by_src[int(w["source_idx"])] += 1
        return {
            "num_windows": len(self.windows),
            "total_steps": total_steps,
            "eval_steps": eval_steps,
            "eval_pos_rate": round(pos_eval / max(eval_steps, 1), 4),
            "windows_by_source_idx": dict(by_src),
            "max_len": self.max_len,
            "emb_dim": self.emb_dim,
        }


def build_sequence_dataset(
    events: List[CanonicalEvent],
    emb_cache: EmbeddingCache,
    normalizer: AuxNormalizer,
    max_len: int = 200,
    stride: int = 100,
    is_train: bool = True,
    target_concept_ids: Optional[Set[str]] = None,
    min_eval_steps_in_window: int = 1,
) -> KTSequenceDataset:
    """
    Group events by student, sort chronologically, and slice into fixed-length windows.

    Anti-double-counting rule for evaluation (`is_train=False`):
      When a student sequence is longer than `max_len`, windows slide by `stride` so later
      events still receive warm context of length `max_len - stride`, while `eval_mask` is
      set to 1.0 ONLY on the newly covered non-overlapping tail `[overlap:]` of each window.
      This guarantees every evaluation event is scored **exactly once** with maximum warm context.

    Cold-start evaluation (`target_concept_ids` provided):
      Full student history (warm + cold events) stays in context, while `eval_mask` is 1.0
      ONLY on steps where `event.concept_id in target_concept_ids`.
    """
    if stride <= 0 or stride > max_len:
        raise ValueError(f"stride must be in (0, max_len], got stride={stride}, max_len={max_len}.")

    # Build compact local embedding lookup table (saves RAM and disk size)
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
            # Need at least 2 steps to have a non-trivial history -> next-step pair
            continue

        emb_idx_arr = np.empty(n, dtype=np.int32)
        y_arr = np.empty(n, dtype=np.float32)
        aux_arr = np.empty((n, NUM_AUX_FEATURES), dtype=np.float32)
        aux_mask_arr = np.empty((n, NUM_AUX_FEATURES), dtype=np.float32)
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
            if target_concept_ids is not None:
                target_arr[t] = 1.0 if e.concept_id in target_concept_ids else 0.0

        hist_arr = _compute_causal_concept_history(seq)
        src_name = seq[0].source
        src_idx = source_map.get(src_name, len(source_map))

        # Step 0 has no prior interaction history; exclude step 0 from loss/eval on warm splits
        # (for cold-start splits, keep target_arr as-is if a cold concept appears at step > 0,
        # and still mask step 0 since there is zero student history at t=0)
        target_arr[0] = 0.0

        start = 0
        prev_end = 0
        while start < n:
            end = min(start + max_len, n)
            w_eval = target_arr[start:end].copy()

            if not is_train and prev_end > start:
                # Score only the newly covered suffix so no event is double-counted
                overlap = prev_end - start
                w_eval[:overlap] = 0.0

            if int(w_eval.sum()) >= min_eval_steps_in_window:
                windows.append(
                    {
                        "emb_idx": emb_idx_arr[start:end],
                        "y": y_arr[start:end],
                        "aux": aux_arr[start:end],
                        "aux_mask": aux_mask_arr[start:end],
                        "hist_feats": hist_arr[start:end],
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
    return KTSequenceDataset(windows=windows, emb_matrix=emb_matrix, max_len=max_len)


def make_balanced_dataloader(
    dataset: KTSequenceDataset,
    batch_size: int = 64,
    shuffle: bool = True,
    balance_sources: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """
    Build a DataLoader. When `balance_sources=True` (for joint ASSISTments + Junyi training),
    uses inverse-frequency WeightedRandomSampler so neither platform dominates gradient updates.
    """
    if balance_sources and len(dataset) > 0:
        src_counts: Dict[int, int] = defaultdict(int)
        for w in dataset.windows:
            src_counts[int(w["source_idx"])] += 1
        if len(src_counts) > 1:
            weights = [1.0 / float(src_counts[int(w["source_idx"])]) for w in dataset.windows]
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
) -> Path:
    """Serialize prebuilt KTSequenceDatasets + train-fitted AuxNormalizer to a single .pt file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "normalizer": normalizer.to_dict(),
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
    """Load prebuilt KTSequenceDatasets + AuxNormalizer from disk."""
    payload = torch.load(Path(bundle_path), map_location="cpu", weights_only=False)
    normalizer = AuxNormalizer.from_dict(payload["normalizer"])
    splits = {
        name: KTSequenceDataset(
            windows=spec["windows"],
            emb_matrix=spec["emb_matrix"],
            max_len=int(spec["max_len"]),
        )
        for name, spec in payload["splits"].items()
    }
    return splits, normalizer, dict(payload.get("meta", {}))


def build_and_save_bundle(
    dataset_names: Sequence[str],
    splits_root: str | Path,
    emb_dir: str | Path,
    out_path: str | Path,
    emb_name: Optional[str] = None,
    max_len: int = 200,
    train_stride: int = 100,
    eval_stride: int = 100,
) -> Tuple[Dict[str, KTSequenceDataset], AuxNormalizer, Dict[str, Any]]:
    """
    End-to-end builder for single-LMS ("assistments" or "junyi") or joint
    (["assistments", "junyi"]) training bundles.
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

    # Fit AuxNormalizer strictly on train split only (zero val/test leakage)
    normalizer = AuxNormalizer.fit(raw_splits["train"])

    built: Dict[str, KTSequenceDataset] = {
        "train": build_sequence_dataset(
            raw_splits["train"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=train_stride,
            is_train=True,
        ),
        "val": build_sequence_dataset(
            raw_splits["val"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
        ),
        "test_seen": build_sequence_dataset(
            raw_splits["test_seen"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
        ),
        "test_cold": build_sequence_dataset(
            raw_splits["test_cold_context"],
            emb_cache=emb_cache,
            normalizer=normalizer,
            max_len=max_len,
            stride=eval_stride,
            is_train=False,
            target_concept_ids=cold_concepts,
        ),
    }

    meta = {
        "datasets": names,
        "cache_name": cache_name,
        "max_len": max_len,
        "train_stride": train_stride,
        "eval_stride": eval_stride,
        "num_cold_concepts": len(cold_concepts),
        "split_summaries": {k: v.summary() for k, v in built.items()},
    }
    save_dataset_bundle(out_path, built, normalizer, meta)
    return built, normalizer, meta
