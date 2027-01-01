from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

AUX_FEATURE_NAMES: Tuple[str, ...] = (
    "attempt_count",     # raw [1, 50]; kt/dataset.py applies log1p at index 0
    "log_duration_sec",  # log1p(clip(duration_sec, 0, 3600))
    "log_hint_count",    # log1p(clip(hint_count, 0, 20))
    "used_any_hint",     # binary 0.0 / 1.0
)

AUX_DIM: int = len(AUX_FEATURE_NAMES)

VALID_GRANULARITIES: Tuple[str, ...] = ("item", "quiz", "section")

_WS_RE = re.compile(r"\s+")


def normalize_concept_text(text: str) -> str:
    """Shared text normalization across LMS adapters."""
    s = (
        str(text or "")
        .replace("\xa0", " ")
        .replace("’", "'")
        .replace("_", " ")
        .replace("×", "x")
    )
    return _WS_RE.sub(" ", s).strip()


# Backward-compatible alias used in 01_split.ipynb
normalize_text = normalize_concept_text


@dataclass(frozen=True)
class CanonicalEvent:
    """
    Domain-agnostic canonical learning event shared across all LMS adapters.
    Note: `student_id` and `concept_group_id` are pipeline/split metadata only
    and must NEVER be fed into the KT model.
    """

    student_id: str
    concept_id: str
    concept_group_id: str
    timestamp: float
    granularity: str
    score: float
    passed: bool
    concept_text: str
    aux: Tuple[float, ...]
    aux_mask: Tuple[int, ...]
    source: str
    has_text: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.student_id:
            raise ValueError("student_id must be non-empty.")
        if not self.concept_id:
            raise ValueError("concept_id must be non-empty.")
        if not self.concept_group_id:
            raise ValueError("concept_group_id must be non-empty.")
        if self.granularity not in VALID_GRANULARITIES:
            raise ValueError(f"Invalid granularity '{self.granularity}'.")
        if not self.concept_text or not self.concept_text.strip():
            raise ValueError("concept_text must be non-empty (no-text fallback is disabled).")
        if not self.has_text:
            raise ValueError("has_text must be True (no-text fallback is disabled).")
        if len(self.aux) != len(AUX_FEATURE_NAMES) or len(self.aux_mask) != len(AUX_FEATURE_NAMES):
            raise ValueError(
                f"aux and aux_mask must have length {len(AUX_FEATURE_NAMES)}, "
                f"got {len(self.aux)} and {len(self.aux_mask)}."
            )
        if not (0.0 <= float(self.score) <= 1.0):
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score}.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "student_id": self.student_id,
            "concept_id": self.concept_id,
            "concept_group_id": self.concept_group_id,
            "timestamp": float(self.timestamp),
            "granularity": self.granularity,
            "score": float(self.score),
            "passed": bool(self.passed),
            "concept_text": self.concept_text,
            "has_text": True,
            "aux": [float(x) for x in self.aux],
            "aux_mask": [int(m) for m in self.aux_mask],
            "source": self.source,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CanonicalEvent":
        return cls(
            student_id=str(d["student_id"]),
            concept_id=str(d["concept_id"]),
            concept_group_id=str(d.get("concept_group_id") or d["concept_id"]),
            timestamp=float(d["timestamp"]),
            granularity=str(d.get("granularity", "item")),
            score=float(d["score"]),
            passed=bool(d["passed"]),
            concept_text=str(d["concept_text"]),
            has_text=bool(d.get("has_text", True)),
            aux=tuple(float(x) for x in d["aux"]),
            aux_mask=tuple(int(m) for m in d["aux_mask"]),
            source=str(d["source"]),
            meta=dict(d.get("meta") or {}),
        )


def save_events_jsonl(events: Iterable[CanonicalEvent], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_events_jsonl(path: str | Path) -> List[CanonicalEvent]:
    events: List[CanonicalEvent] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(CanonicalEvent.from_dict(json.loads(line)))
    return events


def summarize_events(events: List[CanonicalEvent]) -> Dict[str, Any]:
    if not events:
        return {"num_events": 0}
    students = {e.student_id for e in events}
    concepts = {e.concept_id for e in events}
    groups = {e.concept_group_id for e in events}
    texts = {e.concept_text for e in events}
    mean_score = sum(e.score for e in events) / len(events)
    aux_obs_rates = [
        round(sum(e.aux_mask[j] for e in events) / len(events), 4)
        for j in range(len(AUX_FEATURE_NAMES))
    ]
    return {
        "source": events[0].source,
        "num_events": len(events),
        "num_students": len(students),
        "num_concepts": len(concepts),
        "num_concept_groups": len(groups),
        "num_unique_texts": len(texts),
        "mean_score": round(mean_score, 4),
        "aux_observed_rate": dict(zip(AUX_FEATURE_NAMES, aux_obs_rates)),
    }


def _stable_hash_unit(key: str, seed: str) -> float:
    """Map (seed, key) deterministically to [0.0, 1.0)."""
    digest = hashlib.sha256(f"{seed}::{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def select_cold_concepts(
    events: List[CanonicalEvent],
    cold_concept_ratio: float = 0.15,
    seed: str = "kt_hybrid_v1",
) -> Tuple[Set[str], Set[str]]:
    """
    Hold out cold concepts by connected components of (concept_group_id, normalized_text).
    Guarantees that sibling exercises (e.g. Basic/Standard Junyi variants) and duplicate
    skill texts are never split across train/val and test_cold_context.

    Returns:
        (cold_concepts, cold_concept_groups)
    """
    if cold_concept_ratio <= 0.0 or not events:
        return set(), set()

    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for e in events:
        g_node = f"G::{e.concept_group_id}"
        t_node = f"T::{normalize_concept_text(e.concept_text).lower()}"
        parent.setdefault(g_node, g_node)
        parent.setdefault(t_node, t_node)
        _union(g_node, t_node)

    cluster_concepts: Dict[str, Set[str]] = {}
    cluster_groups: Dict[str, Set[str]] = {}
    for e in events:
        root = _find(f"G::{e.concept_group_id}")
        cluster_concepts.setdefault(root, set()).add(e.concept_id)
        cluster_groups.setdefault(root, set()).add(e.concept_group_id)

    ranked_clusters = sorted(
        cluster_concepts.keys(),
        key=lambda r: _stable_hash_unit(f"cluster::{r}", seed),
    )
    n_cold = max(1, int(round(len(ranked_clusters) * cold_concept_ratio)))

    cold_concepts: Set[str] = set()
    cold_groups: Set[str] = set()
    for r in ranked_clusters[:n_cold]:
        cold_concepts.update(cluster_concepts[r])
        cold_groups.update(cluster_groups[r])

    return cold_concepts, cold_groups


def assign_splits(
    events: List[CanonicalEvent],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    cold_concept_ratio: float = 0.15,
    seed: str = "kt_hybrid_v1",
) -> Tuple[Dict[str, List[CanonicalEvent]], Set[str]]:
    """
    Deterministic student-disjoint split + group-based semantic cold-concept holdout.

    Returns:
        splits: dict with keys {"train", "val", "test_seen", "test_cold_context"}
        cold_concepts: set of held-out concept_ids
    """
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in [0, 1) and sum to < 1.")

    # 1. Student-disjoint partition
    students = sorted({e.student_id for e in events})
    student_split: Dict[str, str] = {}
    for sid in students:
        u = _stable_hash_unit(f"student::{sid}", seed)
        if u < test_ratio:
            student_split[sid] = "test"
        elif u < test_ratio + val_ratio:
            student_split[sid] = "val"
        else:
            student_split[sid] = "train"

    # 2. Group + text connected-component cold-concept holdout
    cold_concepts, _ = select_cold_concepts(events, cold_concept_ratio=cold_concept_ratio, seed=seed)

    # 3. Partition events into train, val, test_seen, test_cold_context
    splits: Dict[str, List[CanonicalEvent]] = {
        "train": [],
        "val": [],
        "test_seen": [],
        "test_cold_context": [],
    }
    test_by_student: Dict[str, List[CanonicalEvent]] = {}

    for e in events:
        sp = student_split[e.student_id]
        if sp == "train":
            if e.concept_id not in cold_concepts:
                splits["train"].append(e)
        elif sp == "val":
            if e.concept_id not in cold_concepts:
                splits["val"].append(e)
        else:
            test_by_student.setdefault(e.student_id, []).append(e)

    # test_seen: non-cold events of test students
    # test_cold_context: full history of test students with >=1 cold event (warm context -> cold targets)
    for seq in test_by_student.values():
        if any(e.concept_id in cold_concepts for e in seq):
            splits["test_cold_context"].extend(seq)
        for e in seq:
            if e.concept_id not in cold_concepts:
                splits["test_seen"].append(e)

    verify_split_leakage(splits, cold_concepts)
    return splits, cold_concepts


def assign_student_kfold_splits(
    events: List[CanonicalEvent],
    n_splits: int = 5,
    seed: str = "kt_hybrid_v1",
) -> List[Tuple[List[CanonicalEvent], List[CanonicalEvent]]]:
    """
    Deterministic student-disjoint K-fold CV splits (for 5-fold CV on train+val pool).
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")

    students = sorted(
        {e.student_id for e in events},
        key=lambda sid: _stable_hash_unit(f"kfold::{sid}", seed),
    )
    student_to_fold: Dict[str, int] = {sid: idx % n_splits for idx, sid in enumerate(students)}

    folds: List[Tuple[List[CanonicalEvent], List[CanonicalEvent]]] = []
    for val_fold in range(n_splits):
        tr_ev = [e for e in events if student_to_fold[e.student_id] != val_fold]
        va_ev = [e for e in events if student_to_fold[e.student_id] == val_fold]
        folds.append((tr_ev, va_ev))
    return folds


def verify_split_leakage(
    splits: Dict[str, List[CanonicalEvent]],
    cold_concepts: Set[str],
) -> None:
    """Assert zero student, concept-group, and cold-text leakage across splits."""
    tr_stu = {e.student_id for e in splits["train"]}
    va_stu = {e.student_id for e in splits["val"]}
    te_stu = {e.student_id for e in splits["test_seen"]} | {e.student_id for e in splits["test_cold_context"]}

    if not (tr_stu.isdisjoint(va_stu) and tr_stu.isdisjoint(te_stu) and va_stu.isdisjoint(te_stu)):
        raise AssertionError("Student leakage detected across train/val/test splits!")

    if cold_concepts:
        tr_grp = {e.concept_group_id for e in splits["train"]}
        va_grp = {e.concept_group_id for e in splits["val"]}
        cold_grp = {
            e.concept_group_id
            for e in splits["test_cold_context"]
            if e.concept_id in cold_concepts
        }
        if not tr_grp.isdisjoint(cold_grp):
            raise AssertionError(f"Cold concept-group leakage in train: {tr_grp & cold_grp}")
        if not va_grp.isdisjoint(cold_grp):
            raise AssertionError(f"Cold concept-group leakage in val: {va_grp & cold_grp}")

        tr_txt = {normalize_concept_text(e.concept_text).lower() for e in splits["train"]}
        cold_txt = {
            normalize_concept_text(e.concept_text).lower()
            for e in splits["test_cold_context"]
            if e.concept_id in cold_concepts
        }
        if not tr_txt.isdisjoint(cold_txt):
            raise AssertionError(f"Cold concept-text leakage in train: {tr_txt & cold_txt}")


def assign_lofo_splits(
    events: List[CanonicalEvent],
    held_out_filiere: str,
    val_ratio: float = 0.15,
    seed: str = "kt_hybrid_v1",
) -> Dict[str, List[CanonicalEvent]]:
    """
    Leave-One-Filière-Out split using event.meta['filiere'].
    Any student present in the held-out filière is strictly excluded from train/val.
    """
    test_events = [e for e in events if e.meta.get("filiere") == held_out_filiere]
    test_students = {e.student_id for e in test_events}

    pool_events = [e for e in events if e.student_id not in test_students]
    pool_students = sorted({e.student_id for e in pool_events})

    val_students = {
        sid for sid in pool_students
        if _stable_hash_unit(f"lofo_val::{held_out_filiere}::{sid}", seed) < val_ratio
    }
    train_events = [e for e in pool_events if e.student_id not in val_students]
    val_events = [e for e in pool_events if e.student_id in val_students]

    assert not (test_students & {e.student_id for e in train_events}), "LOFO student leakage!"
    assert not (test_students & {e.student_id for e in val_events}), "LOFO student leakage!"
    return {"train": train_events, "val": val_events, "test": test_events}