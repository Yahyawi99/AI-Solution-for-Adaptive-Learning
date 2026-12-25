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


def from_assistments(
    clean_csv: str | Path,
    source_id: str = "assistments_0910",
    max_rows: Optional[int] = None,
    max_response_ms: float = 3_600_000.0,
) -> List[CanonicalEvent]:
    """
    Thin stateless adapter for cleaned skill_builder_clean.csv.
    Populates real skill_name text (has_text=True) and supported behavioral aux signals;
    sets struct_mask=False (Moodle structural fields are unobserved).
    """
    df = pd.read_csv(Path(clean_csv))
    if max_rows is not None:
        df = df.head(max_rows)
    s_hash = _schema_hash(list(df.columns))

    events: List[CanonicalEvent] = []
    for row in df.itertuples(index=False):
        concept_text = normalize_text(getattr(row, "skill_name", None))
        has_text = concept_text is not None

        correct = int(float(getattr(row, "correct")) >= 1.0)

        att = _safe_float(getattr(row, "attempt_count", None))
        att_val, att_mask = (max(0.0, att), True) if att is not None else (0.0, False)

        ms = _safe_float(getattr(row, "ms_first_response", None))
        if ms is not None and ms >= 0:
            dur_val, dur_mask = math.log1p(min(ms, max_response_ms)), True
        else:
            dur_val, dur_mask = 0.0, False

        h_cnt = _safe_float(getattr(row, "hint_count", None))
        h_tot = _safe_float(getattr(row, "hint_total", None))
        if h_cnt is not None and h_tot is not None and h_tot > 0:
            hint_val, hint_mask = min(1.0, max(0.0, h_cnt / h_tot)), True
        elif h_cnt is not None and h_tot == 0:
            hint_val, hint_mask = 0.0, True
        else:
            hint_val, hint_mask = 0.0, False

        bh = _safe_float(getattr(row, "bottom_hint", None))
        bh_val, bh_mask = (1.0 if bh >= 1.0 else 0.0, True) if bh is not None else (0.0, False)

        fa = _safe_float(getattr(row, "first_action", None))
        fa_val, fa_mask = (1.0 if fa == 1.0 else 0.0, True) if fa is not None else (0.0, False)

        skill_clean = str(int(_safe_float(getattr(row, "skill_id"))))
        event = CanonicalEvent(
            student_id=f"{source_id}:{int(float(getattr(row, 'user_id')))}",
            timestamp=float(getattr(row, "order_id")),
            concept_id=f"{source_id}:{skill_clean}",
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
            schema_hash=s_hash,
        )
        event.validate()
        events.append(event)

    return events
