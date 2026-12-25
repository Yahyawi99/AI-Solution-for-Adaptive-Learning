from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from adapters.schema import CanonicalEvent, normalize_text, stable_hash

logger = logging.getLogger(__name__)

ADAPTER_VERSION = "1.0.1"
CONTRACT_VERSION = "1.0.0"

AUX_FEATURE_NAMES = (
    "log_attempts",
    "log_duration_proxy",
    "hint_ratio",
    "bottom_hint",
    "first_action_attempt",
)
STRUCT_FEATURE_NAMES = (
    "section_order_norm",
    "log_section_activity_count",
)


def _schema_hash(columns: List[str]) -> str:
    return stable_hash(",".join(sorted(columns)))[:12]


def _contract_hash() -> str:
    payload = (
        f"{CONTRACT_VERSION}|aux={','.join(AUX_FEATURE_NAMES)}"
        f"|struct={','.join(STRUCT_FEATURE_NAMES)}"
    )
    return stable_hash(payload)[:12]


def _safe_float(val) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    try:
        v = float(val)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return None


def _safe_int_id(val) -> Optional[str]:
    v = _safe_float(val)
    if v is None:
        if val is None or pd.isna(val):
            return None
        s = str(val).strip()
        return s or None
    return str(int(v)) if v.is_integer() else str(v)


def _has_nonempty_str(val) -> bool:
    return val is not None and not pd.isna(val) and bool(str(val).strip())


def from_delfi22(
    clean_csv: str | Path,
    source_id: str = "delfi22",
    mastery_threshold: float = 0.70,
    max_duration_ms: float = 7_200_000.0,
    stats: Optional[Dict[str, int]] = None,
) -> List[CanonicalEvent]:
    """
    Thin stateless adapter for cleaned delfi22_clean.csv.
    Populates Moodle structural fallback signals (struct/struct_mask) with normalized
    course_id keys, safely guards quiz_id/section_id, and sets has_text=False when absent.
    """
    df = pd.read_csv(Path(clean_csv))
    raw_schema_hash = _schema_hash(list(df.columns))
    contract_hash = _contract_hash()

    course_max_sec: Dict[str, float] = {}
    if {"course_id", "section_order"}.issubset(df.columns):
        valid_sec = df.dropna(subset=["course_id", "section_order"]).copy()
        valid_sec["_cid_key"] = valid_sec["course_id"].map(_safe_int_id)
        valid_sec["_sec_ord"] = valid_sec["section_order"].map(_safe_float)
        valid_sec = valid_sec.dropna(subset=["_cid_key", "_sec_ord"])
        if not valid_sec.empty:
            course_max_sec = valid_sec.groupby("_cid_key")["_sec_ord"].max().to_dict()

    counters = {
        "total_rows": len(df),
        "emitted": 0,
        "skipped_missing_keys": 0,
        "fallback_section_to_quiz": 0,
        "missing_struct_order": 0,
        "missing_text": 0,
    }

    events: List[CanonicalEvent] = []
    for row in df.itertuples(index=False):
        score = _safe_float(getattr(row, "score", None))
        ts = _safe_float(getattr(row, "timefinish", None))
        uid = _safe_int_id(getattr(row, "user_id", None))
        if score is None or ts is None or uid is None:
            counters["skipped_missing_keys"] += 1
            continue

        score = min(1.0, max(0.0, score))
        passed = int(score >= mastery_threshold)

        sec_id = _safe_int_id(getattr(row, "section_id", None))
        quiz_id = _safe_int_id(getattr(row, "quiz_id", None))
        if sec_id is not None:
            concept_id = f"{source_id}:sec_{sec_id}"
        elif quiz_id is not None:
            concept_id = f"{source_id}:quiz_{quiz_id}"
            counters["fallback_section_to_quiz"] += 1
        else:
            counters["skipped_missing_keys"] += 1
            continue

        raw_text = getattr(row, "concept_text", None)
        concept_text = normalize_text(raw_text) if raw_text is not None else None
        has_text = concept_text is not None
        if not has_text:
            counters["missing_text"] += 1

        att = _safe_float(getattr(row, "attempt_count", None))
        att_val, att_mask = (math.log1p(max(1.0, att)), True) if att is not None else (0.0, False)

        dur = _safe_float(getattr(row, "duration_ms", None))
        if dur is not None and dur >= 0.0:
            dur_val, dur_mask = math.log1p(min(dur, max_duration_ms)), True
        else:
            dur_val, dur_mask = 0.0, False

        cid_key = _safe_int_id(getattr(row, "course_id", None))
        sec_ord = _safe_float(getattr(row, "section_order", None))
        max_ord = course_max_sec.get(cid_key) if cid_key is not None else None
        if sec_ord is not None and max_ord is not None and max_ord > 0.0:
            ord_val, ord_mask = min(1.0, max(0.0, sec_ord / max_ord)), True
        else:
            ord_val, ord_mask = 0.0, False
            counters["missing_struct_order"] += 1

        seq_raw = getattr(row, "section_sequence", None)
        if _has_nonempty_str(seq_raw):
            n_items = len([x for x in str(seq_raw).split(",") if x.strip()])
            seq_val, seq_mask = math.log1p(n_items), True
        else:
            seq_val, seq_mask = 0.0, False

        event = CanonicalEvent(
            student_id=f"{source_id}:{uid}",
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
            schema_hash=raw_schema_hash,
        )
        if hasattr(event, "contract_hash"):
            object.__setattr__(event, "contract_hash", contract_hash)

        event.validate()
        events.append(event)
        counters["emitted"] += 1

    if stats is not None:
        stats.clear()
        stats.update(counters)
    logger.info("from_delfi22 stats (%s): %s", source_id, counters)
    return events
