from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from adapters.schema import (
    CanonicalEvent,
    normalize_concept_text,
    save_events_jsonl,
    summarize_events,
)


def _collapse_multi_skill_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    ASSISTments 2009-2010 explodes problems tagged with multiple skills into duplicate
    (user_id, order_id) rows with identical outcomes. Collapsing them prevents leaking
    the exact same problem attempt across adjacent sequence timesteps.
    """
    if "order_id" not in df.columns:
        return df

    dup_mask = df.duplicated(subset=["user_id", "order_id"], keep=False)
    if not dup_mask.any():
        return df

    single_df = df[~dup_mask]
    multi_df = df[dup_mask].copy()

    # Deterministic skill combination sorted by skill_name
    multi_df = multi_df.sort_values(["user_id", "order_id", "skill_name"], kind="mergesort")
    agg_dict = {c: "first" for c in multi_df.columns if c not in {"user_id", "order_id"}}
    agg_dict["skill_name"] = lambda s: " + ".join(dict.fromkeys(str(x) for x in s if pd.notna(x)))
    if "skill_id" in multi_df.columns:
        agg_dict["skill_id"] = lambda s: "|".join(dict.fromkeys(str(x) for x in s if pd.notna(x)))

    collapsed = multi_df.groupby(["user_id", "order_id"], sort=False, as_index=False).agg(agg_dict)
    combined = pd.concat([single_df, collapsed], ignore_index=True)
    return combined


def load_assistments_events(
    cleaned_csv: str | Path = "../data/cleaned/assistments/assistments_cleaned.csv",
    output_jsonl: Optional[str | Path] = "../data/processed/assistments_events.jsonl",
    collapse_multi_skill: bool = True,
    min_events_per_student: int = 10,
    max_sec_taken: float = 3_600.0,
    max_attempt_cnt: float = 50.0,
    max_hint_cnt: float = 20.0,
) -> List[CanonicalEvent]:
    """
    Convert cleaned ASSISTments CSV into domain-agnostic CanonicalEvents aligned
    with the Junyi adapter's 4-dim universal aux schema and text normalization.
    """
    df = pd.read_csv(cleaned_csv)

    # Validate core columns
    if "user_id" not in df.columns or "correct" not in df.columns:
        raise ValueError("ASSISTments CSV must contain 'user_id' and 'correct'.")
    if "skill_name" not in df.columns:
        raise ValueError("ASSISTments CSV must contain 'skill_name' (no-text fallback is disabled).")

    # Drop rows without skill_name or valid correctness
    df = df.dropna(subset=["user_id", "skill_name", "correct"]).copy()
    df["skill_name"] = df["skill_name"].map(normalize_concept_text)
    df = df[df["skill_name"].str.len() > 0].copy()

    # Collapse multi-skill exploded rows on (user_id, order_id)
    if collapse_multi_skill:
        df = _collapse_multi_skill_rows(df)

    # Determine chronological sort & timestamp column
    if "timestamp" in df.columns:
        ts_series = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df[ts_series.notna()].copy()
        df["_ts"] = ts_series[ts_series.notna()].astype("float64")
    elif "order_id" in df.columns:
        ts_series = pd.to_numeric(df["order_id"], errors="coerce")
        df = df[ts_series.notna()].copy()
        df["_ts"] = ts_series[ts_series.notna()].astype("float64")
    else:
        df["_ts"] = np.arange(len(df), dtype="float64")

    df["_row_order"] = np.arange(len(df), dtype=np.int64)
    df = df.sort_values(["user_id", "_ts", "_row_order"], kind="mergesort").reset_index(drop=True)

    # Filter very short student histories
    if min_events_per_student > 1:
        counts = df["user_id"].value_counts()
        keep_users = counts[counts >= min_events_per_student].index
        df = df[df["user_id"].isin(keep_users)].reset_index(drop=True)

    # Normalize duration column to SECONDS (handles ms_first_response, overlap_time, or duration_sec)
    if "duration_sec" in df.columns:
        dur_raw = pd.to_numeric(df["duration_sec"], errors="coerce")
    elif "ms_first_response" in df.columns:
        dur_raw = pd.to_numeric(df["ms_first_response"], errors="coerce") / 1000.0
    elif "overlap_time" in df.columns:
        dur_raw = pd.to_numeric(df["overlap_time"], errors="coerce") / 1000.0
    else:
        dur_raw = pd.Series(np.nan, index=df.index, dtype="float64")

    # Negative ms_first_response values in ASSISTments are sensor glitches -> treat as missing
    dur_raw = dur_raw.where(dur_raw >= 0.0, np.nan)
    df["_dur_sec"] = dur_raw.clip(0.0, max_sec_taken)
    df["_has_dur"] = dur_raw.notna().astype("int8")

    # Attempts
    if "attempt_count" in df.columns:
        att_raw = pd.to_numeric(df["attempt_count"], errors="coerce")
        att_raw = att_raw.where(att_raw >= 0.0, np.nan)
        df["_att"] = att_raw.clip(1.0, max_attempt_cnt)
        df["_has_att"] = att_raw.notna().astype("int8")
    else:
        df["_att"] = np.nan
        df["_has_att"] = np.int8(0)

    # Hints
    if "hint_count" in df.columns:
        hint_raw = pd.to_numeric(df["hint_count"], errors="coerce")
        hint_raw = hint_raw.where(hint_raw >= 0.0, np.nan)
        df["_hcnt"] = hint_raw.clip(0.0, max_hint_cnt)
        df["_has_hcnt"] = hint_raw.notna().astype("int8")
    else:
        df["_hcnt"] = np.nan
        df["_has_hcnt"] = np.int8(0)

    has_skill_id = "skill_id" in df.columns
    events: List[CanonicalEvent] = []
    last_ts_by_student: Dict[str, float] = {}

    for row in df.itertuples(index=False):
        concept_text = row.skill_name
        sid = f"assist:{str(row.user_id).strip()}"

        if has_skill_id and pd.notna(row.skill_id) and str(row.skill_id).strip():
            cid = f"assist:{str(row.skill_id).strip()}"
        else:
            cid = f"assist:{concept_text.lower()}"

        # Primary skill group for leak-free cold-concept splitting
        primary_skill = concept_text.split(" + ")[0].strip().lower()
        gid = f"assist_txt:{primary_skill}"

        ts = float(row._ts)
        prev_ts = last_ts_by_student.get(sid)
        if prev_ts is not None and ts <= prev_ts:
            ts = prev_ts + 1e-3
        last_ts_by_student[sid] = ts

        score = float(np.clip(float(row.correct), 0.0, 1.0))
        passed = score >= 0.5

        has_att = int(row._has_att)
        att = float(row._att) if has_att else 0.0

        has_dur = int(row._has_dur)
        log_dur = math.log1p(float(row._dur_sec)) if has_dur else 0.0

        has_hcnt = int(row._has_hcnt)
        hcnt = float(row._hcnt) if has_hcnt else 0.0
        log_hcnt = math.log1p(hcnt) if has_hcnt else 0.0
        used_hint = 1.0 if (has_hcnt and hcnt > 0.0) else 0.0
        has_hflag = has_hcnt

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
                source="assistments",
            )
        )

    if output_jsonl is not None:
        save_events_jsonl(events, output_jsonl)

    return events


if __name__ == "__main__":
    ev = load_assistments_events()
    print(json.dumps(summarize_events(ev), indent=2))