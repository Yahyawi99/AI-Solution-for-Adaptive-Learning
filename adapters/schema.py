from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

Granularity = Literal["item", "quiz", "section"]

REDACTION_TOKENS: Set[str] = {
    "<removed>", "removed", "<redacted>", "redacted", "n/a", "none", "null",
}

AUX_FEATURE_NAMES: Tuple[str, ...] = (
    "attempt_count",       # Observed in ASSISTments + Moodle
    "log_duration_ms",     # Observed in ASSISTments + Moodle
    "hint_ratio",          # Observed in ASSISTments only
    "bottom_hint",         # Observed in ASSISTments only
    "first_action_hint",   # Observed in ASSISTments only
)

STRUCT_FEATURE_NAMES: Tuple[str, ...] = (
    "section_order_norm",          # section_order / max_section_order in course [0, 1]
    "log_section_activity_count",  # log1p(len(sequence.split(","))) neighborhood density
)


def normalize_text(text: Optional[str]) -> Optional[str]:
    """Sanitize HTML/whitespace and map privacy redactions (<removed>) to None."""
    if text is None:
        return None
    raw = str(text).strip()
    if raw.lower() in REDACTION_TOKENS:
        return None
    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or cleaned.lower() in REDACTION_TOKENS:
        return None
    return cleaned


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_to_unit_float(value: str) -> float:
    return int(stable_hash(value)[:8], 16) / float(0xFFFFFFFF)


@dataclass(frozen=True)
class CanonicalEvent:
    student_id: str                 # "{source_id}:{raw_user_id}"
    timestamp: float                # Chronological sort key
    concept_id: str                 # "{source_id}:{raw_concept_id}"
    concept_text: Optional[str]     # Real text if available, else None
    has_text: bool                  # True iff real text is present (never <removed>)
    granularity: Granularity        # "item" | "quiz" | "section"
    score: float                    # Continuous mastery signal in [0.0, 1.0]
    passed: int                     # Binary mastery outcome: 0 or 1
    aux: Tuple[float, ...]          # Behavioral signals (aligned with AUX_FEATURE_NAMES)
    aux_mask: Tuple[bool, ...]      # True if observed, False if missing
    struct: Tuple[float, ...]       # Structural fallback signals (aligned with STRUCT_FEATURE_NAMES)
    struct_mask: Tuple[bool, ...]   # True if observed, False if missing
    source_id: str
    adapter_version: str
    schema_hash: str

    def validate(self) -> None:
        if not self.student_id or not self.concept_id:
            raise ValueError("student_id and concept_id must be non-empty.")
        if self.has_text and not self.concept_text:
            raise ValueError(f"has_text=True requires real concept_text ({self.concept_id}).")
        if not self.has_text and self.concept_text is not None:
            raise ValueError(f"has_text=False requires concept_text=None ({self.concept_id}).")
        if self.granularity not in ("item", "quiz", "section"):
            raise ValueError(f"Invalid granularity: {self.granularity}")
        if not (0.0 <= self.score <= 1.0) or math.isnan(self.score):
            raise ValueError(f"Score out of [0, 1]: {self.score}")
        if self.passed not in (0, 1):
            raise ValueError(f"passed must be 0 or 1, got {self.passed}")
        if len(self.aux) != len(AUX_FEATURE_NAMES) or len(self.aux_mask) != len(AUX_FEATURE_NAMES):
            raise ValueError("aux / aux_mask length mismatch.")
        if len(self.struct) != len(STRUCT_FEATURE_NAMES) or len(self.struct_mask) != len(STRUCT_FEATURE_NAMES):
            raise ValueError("struct / struct_mask length mismatch.")
        for vec in (self.aux, self.struct):
            if any(math.isnan(v) or math.isinf(v) for v in vec):
                raise ValueError("NaN/Inf detected in feature vector.")


def assign_splits(
    events: Iterable[CanonicalEvent],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    cold_concept_ratio: float = 0.15,
    seed: str = "kt_hybrid_v1",
) -> Tuple[Dict[str, List[CanonicalEvent]], Set[str]]:
    """Deterministic student-grouped splits + exact-fraction, text-aware cold-concept holdout."""
    event_list = list(events)

    def _split_key(e: CanonicalEvent) -> str:
        if e.has_text and e.concept_text:
            norm = normalize_text(e.concept_text)
            if norm:
                return f"text:{norm.lower()}"
        return f"id:{e.concept_id}"

    key_to_cids: Dict[str, Set[str]] = {}
    for e in event_list:
        key_to_cids.setdefault(_split_key(e), set()).add(e.concept_id)

    sorted_keys = sorted(
        key_to_cids.keys(),
        key=lambda sk: hash_to_unit_float(f"{seed}:concept:{sk}"),
    )
    n_cold = int(round(len(sorted_keys) * cold_concept_ratio)) if cold_concept_ratio > 0 else 0
    cold_concepts: Set[str] = set()
    for skey in sorted_keys[:n_cold]:
        cold_concepts.update(key_to_cids[skey])

    splits: Dict[str, List[CanonicalEvent]] = {
        "train": [],
        "val": [],
        "test_seen": [],
        "test_cold_context": [],
    }

    by_student: Dict[str, List[CanonicalEvent]] = {}
    for e in event_list:
        by_student.setdefault(e.student_id, []).append(e)

    for sid, seq in by_student.items():
        seq.sort(key=lambda x: x.timestamp)
        r = hash_to_unit_float(f"{seed}:student:{sid}")

        if r < test_ratio:
            seen_events = [e for e in seq if e.concept_id not in cold_concepts]
            has_cold = any(e.concept_id in cold_concepts for e in seq)
            if seen_events:
                splits["test_seen"].extend(seen_events)
            if has_cold and len(seq) >= 2:
                splits["test_cold_context"].extend(seq)
        elif r < test_ratio + val_ratio:
            splits["val"].extend(e for e in seq if e.concept_id not in cold_concepts)
        else:
            splits["train"].extend(e for e in seq if e.concept_id not in cold_concepts)

    return splits, cold_concepts


def save_events_jsonl(events: Iterable[CanonicalEvent], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in events:
            e.validate()
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
    return out_path


def load_events_jsonl(path: str | Path) -> List[CanonicalEvent]:
    events: List[CanonicalEvent] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["aux"] = tuple(row["aux"])
            row["aux_mask"] = tuple(row["aux_mask"])
            row["struct"] = tuple(row["struct"])
            row["struct_mask"] = tuple(row["struct_mask"])
            row.pop("type", None)
            events.append(CanonicalEvent(**row))
    return events