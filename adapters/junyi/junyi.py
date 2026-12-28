from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from adapters.schema import (
    CanonicalEvent,
    normalize_concept_text,
    save_events_jsonl,
    summarize_events,
)


def load_junyi_events(
    cleaned_csv: str | Path = "../data/cleaned/junyi/junyi_cleaned.csv",
    output_jsonl: Optional[str | Path] = "../data/processed/junyi_events.jsonl",
    max_sec_taken: float = 3_600.0,
    max_attempt_cnt: float = 50.0,
    max_hint_cnt: float = 20.0,
) -> List[CanonicalEvent]:
    """
    Convert cleaned & joined Junyi CSV into CanonicalEvents.
    Expects output of junyi_clean.ipynb (already chronologically ordered per uuid).
    """
    df = pd.read_csv(cleaned_csv)

    required = {"uuid", "ucid", "timestamp", "is_correct", "concept_text", "concept_group_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"junyi_cleaned.csv is missing required columns: {sorted(missing)}")

    events: List[CanonicalEvent] = []
    # Track last timestamp per student to break same-second ties strictly monotonically
    last_ts_by_student: Dict[str, float] = {}

    for row in df.itertuples(index=False):
        concept_text = normalize_concept_text(row.concept_text)
        if not concept_text:
            continue

        sid = f"junyi:{str(row.uuid).strip()}"
        cid = f"junyi:{str(row.ucid).strip()}"
        gid = str(row.concept_group_id).strip() or f"junyi_txt:{concept_text.lower()}"

        ts = float(row.timestamp)
        prev_ts = last_ts_by_student.get(sid)
        if prev_ts is not None and ts <= prev_ts:
            ts = prev_ts + 1e-3
        last_ts_by_student[sid] = ts

        score = float(row.is_correct)
        passed = score >= 0.5

        # Aligned 4-dim universal aux vector:
        # (attempt_count, log_duration_sec, log_hint_count, used_any_hint)
        has_att = int(getattr(row, "has_attempt", 1))
        att = min(max(float(getattr(row, "attempt_count", 1.0)), 1.0), max_attempt_cnt) if has_att else 0.0

        has_dur = int(getattr(row, "has_duration", 1))
        dur_sec = min(max(float(getattr(row, "duration_sec", 0.0)), 0.0), max_sec_taken) if has_dur else 0.0
        log_dur = math.log1p(dur_sec) if has_dur else 0.0

        has_hcnt = int(getattr(row, "has_hint_count", 1))
        hcnt = min(max(float(getattr(row, "hint_count", 0.0)), 0.0), max_hint_cnt) if has_hcnt else 0.0
        log_hcnt = math.log1p(hcnt) if has_hcnt else 0.0

        has_hflag = int(getattr(row, "has_hint_flag", 1))
        used_hint = 1.0 if (has_hflag and float(getattr(row, "used_any_hint", 0.0)) > 0.0) else 0.0

        meta = {}
        if hasattr(row, "difficulty") and pd.notna(row.difficulty):
            meta["difficulty"] = str(row.difficulty)
        if hasattr(row, "learning_stage") and pd.notna(row.learning_stage):
            meta["learning_stage"] = str(row.learning_stage)

        events.append(
            CanonicalEvent(
                student_id=sid,
                concept_id=cid,
                concept_group_id=gid,
                timestamp=ts,
                granularity="item",
                score=score,
                passed=passed,
                concept_text=concept_text,
                has_text=True,
                aux=(att, log_dur, log_hcnt, used_hint),
                aux_mask=(has_att, has_dur, has_hcnt, has_hflag),
                source="junyi",
                meta=meta,
            )
        )

    if output_jsonl is not None:
        save_events_jsonl(events, output_jsonl)

    return events


if __name__ == "__main__":
    ev = load_junyi_events()
    print(json.dumps(summarize_events(ev), indent=2))