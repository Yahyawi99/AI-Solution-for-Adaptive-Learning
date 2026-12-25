from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import pandas as pd

from adapters.schema import CanonicalEvent, normalize_text, stable_hash

ADAPTER_VERSION = "1.0.0"


def _schema_hash(columns: List[str]) -> str:
    return stable_hash(",".join(sorted(columns)))[:12]


def _safe_float(val) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _has_nonempty_str(val) -> bool:
    return val is not None and not pd.isna(val) and bool(str(val).strip())


def from_delfi22(
    clean_csv: str | Path,
    source_id: str = "delfi22",
    mastery_threshold: float = 0.70,
    max_duration_ms: float = 7_200_000.0,
) -> List[CanonicalEvent]:
    """
    Thin stateless adapter for cleaned delfi22_clean.csv.
    Populates Moodle structural fallback signals (struct/struct_mask) and sets
    has_text=False when text is absent or redacted.
    """
    df = pd.read_csv(Path(clean_csv))
    s_hash = _schema_hash(list(df.columns))

    # Course-level max section_order for normalized curriculum depth [0, 1]
    course_max_sec = {}
    if {"course_id", "section_order"}.issubset(df.columns):
        course_max_sec = (
            df.dropna(subset=["course_id", "section_order"])
            .groupby("course_id")["section_order"]
            .max()
            .to_dict()
        )

    events: List[CanonicalEvent] = []
    for row in df.itertuples(index=False):
        score = _safe_float(getattr(row, "score", None))
        ts = _safe_float(getattr(row, "timefinish", None))
        uid = _safe_float(getattr(row, "user_id", None))
        if score is None or ts is None or uid is None:
            continue
        score = min(1.0, max(0.0, score))
        passed = int(score >= mastery_threshold)

        # Concept ID: prefer section_id; fall back to quiz_id if unmapped
        sec_id = _safe_float(getattr(row, "section_id", None))
        quiz_id = int(_safe_float(getattr(row, "quiz_id")))
        concept_id = f"{source_id}:sec_{int(sec_id)}" if sec_id is not None else f"{source_id}:quiz_{quiz_id}"

        # Text guard: normalize_text maps <removed>/null/empty -> None
        raw_text = getattr(row, "concept_text", None)
        concept_text = normalize_text(raw_text) if raw_text is not None else None
        has_text = concept_text is not None

        # Moodle provides attempt_count and duration; mask ASSISTMENTS-only aux fields.
        att = _safe_float(getattr(row, "attempt_count", None))
        att_val, att_mask = (max(1.0, att), True) if att is not None else (0.0, False)

        dur = _safe_float(getattr(row, "duration_ms", None))
        if dur is not None and dur >= 0:
            dur_val, dur_mask = math.log1p(min(dur, max_duration_ms)), True
        else:
            dur_val, dur_mask = 0.0, False

        # Structural fallback signals (aligned with STRUCT_FEATURE_NAMES)
        # 0: section_order_norm
        cid = _safe_float(getattr(row, "course_id", None))
        sec_ord = _safe_float(getattr(row, "section_order", None))
        max_ord = course_max_sec.get(int(cid)) if cid is not None else None
        if sec_ord is not None and max_ord and max_ord > 0:
            ord_val, ord_mask = min(1.0, max(0.0, sec_ord / float(max_ord))), True
        else:
            ord_val, ord_mask = 0.0, False

        # 1: log_section_activity_count from section_sequence
        seq_raw = getattr(row, "section_sequence", None)
        if _has_nonempty_str(seq_raw):
            n_items = len([x for x in str(seq_raw).split(",") if x.strip()])
            seq_val, seq_mask = math.log1p(n_items), True
        else:
            seq_val, seq_mask = 0.0, False

        event = CanonicalEvent(
            student_id=f"{source_id}:{int(uid)}",
            timestamp=ts,
            concept_id=concept_id,
            concept_text=concept_text,
            has_text=has_text,
            granularity="quiz",
            score=score,
            passed=passed,
            aux=(att_val, dur_val, 0.0, 0.0, 0.0),
            aux_mask=(att_mask, dur_mask, False, False, False),
            struct=(ord_val, seq_val),
            struct_mask=(ord_mask, seq_mask),
            source_id=source_id,
            adapter_version=ADAPTER_VERSION,
            schema_hash=s_hash,
        )
        event.validate()
        events.append(event)

    return events
