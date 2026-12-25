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


def from_assistments(
    clean_csv: str | Path,
    source_id: str = "assistments_0910",
    max_rows: Optional[int] = None,
    max_response_ms: float = 3_600_000.0,
    drop_unmapped_skill: bool = False,
    stats: Optional[Dict[str, int]] = None,
) -> List[CanonicalEvent]:
    """
    Thin stateless adapter for cleaned skill_builder_clean.csv.
    Populates real skill_name text (has_text=True) when present, safely falls back
    when skill_id is NaN, normalizes attempt_count with log1p, and records lineage.
    """
    df = pd.read_csv(Path(clean_csv))
    if max_rows is not None:
        df = df.head(max_rows)

    raw_schema_hash = _schema_hash(list(df.columns))
    contract_hash = _contract_hash()

    counters = {
        "total_rows": len(df),
        "emitted": 0,
        "skipped_missing_keys": 0,
        "skipped_unmapped_skill": 0,
        "fallback_skill_to_problem": 0,
        "missing_skill_text": 0,
    }

    events: List[CanonicalEvent] = []
    for row in df.itertuples(index=False):
        uid = _safe_int_id(getattr(row, "user_id", None))
        order_id = _safe_float(getattr(row, "order_id", None))
        correct_raw = _safe_float(getattr(row, "correct", None))
        if uid is None or order_id is None or correct_raw is None:
            counters["skipped_missing_keys"] += 1
            continue

        skill_id = _safe_int_id(getattr(row, "skill_id", None))
        prob_id = _safe_int_id(getattr(row, "problem_id", None))

        if skill_id is not None:
            concept_id = f"{source_id}:skill_{skill_id}"
        elif drop_unmapped_skill:
            counters["skipped_unmapped_skill"] += 1
            continue
        elif prob_id is not None:
            concept_id = f"{source_id}:prob_{prob_id}"
            counters["fallback_skill_to_problem"] += 1
        else:
            counters["skipped_missing_keys"] += 1
            continue

        concept_text = normalize_text(getattr(row, "skill_name", None))
        has_text = concept_text is not None
        if not has_text:
            counters["missing_skill_text"] += 1

        correct = int(correct_raw >= 1.0)

        att = _safe_float(getattr(row, "attempt_count", None))
        att_val, att_mask = (math.log1p(max(0.0, att)), True) if att is not None else (0.0, False)

        ms = _safe_float(getattr(row, "ms_first_response", None))
        if ms is not None and ms >= 0.0:
            dur_val, dur_mask = math.log1p(min(ms, max_response_ms)), True
        else:
            dur_val, dur_mask = 0.0, False

        h_cnt = _safe_float(getattr(row, "hint_count", None))
        h_tot = _safe_float(getattr(row, "hint_total", None))
        if h_cnt is not None and h_tot is not None and h_tot > 0.0:
            hint_val, hint_mask = min(1.0, max(0.0, h_cnt / h_tot)), True
        elif h_cnt is not None and h_tot == 0.0:
            hint_val, hint_mask = 0.0, True
        else:
            hint_val, hint_mask = 0.0, False

        bh = _safe_float(getattr(row, "bottom_hint", None))
        bh_val, bh_mask = (1.0 if bh >= 1.0 else 0.0, True) if bh is not None else (0.0, False)

        fa = _safe_float(getattr(row, "first_action", None))
        fa_val, fa_mask = (1.0 if fa == 1.0 else 0.0, True) if fa is not None else (0.0, False)

        event = CanonicalEvent(
            student_id=f"{source_id}:{uid}",
            timestamp=order_id,
            concept_id=concept_id,
            concept_text=concept_text,
            has_text=has_text,
            granularity="item",
            score=float(correct),
            passed=correct,
            aux=(att_val, dur_val, hint_val, bh_val, fa_val),
            aux_mask=(att_mask, dur_mask, hint_mask, bh_mask, fa_mask),
            struct=(0.0, 0.0),
            struct_mask=(False, False),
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
    logger.info("from_assistments stats (%s): %s", source_id, counters)
    return events
