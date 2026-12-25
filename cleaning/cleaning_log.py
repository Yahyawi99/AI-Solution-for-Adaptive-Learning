from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import pandas as pd


@dataclass
class LogEntry:
    timestamp: str
    dataset: str
    step: str          # "1. Profile" | "2. Standardize" | "3. Deduplicate" | "4. Missing" | "5. Outliers" | "6. Select Columns"
    rule: str
    method: str
    rows_affected: int
    before_value: str
    after_value: str


class CleaningLog:
    def __init__(self, dataset: str) -> None:
        self.dataset = dataset
        self.entries: List[LogEntry] = []

    def add(
        self,
        step: str,
        rule: str,
        method: str,
        rows_affected: int,
        before_value: Any,
        after_value: Any,
    ) -> None:
        self.entries.append(
            LogEntry(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                dataset=self.dataset,
                step=step,
                rule=rule,
                method=method,
                rows_affected=int(rows_affected),
                before_value=str(before_value),
                after_value=str(after_value),
            )
        )

    def to_df(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(e) for e in self.entries])

    def save(self, out_dir: str | Path, prefix: str | None = None) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        name = prefix or self.dataset
        df = self.to_df()
        csv_path = out_path / f"{name}_cleaning_log.csv"
        df.to_csv(csv_path, index=False)

        # Zero-dependency Markdown export for docs/reports
        md_path = out_path / f"{name}_cleaning_log.md"
        cols = ["step", "rule", "method", "rows_affected", "before_value", "after_value"]
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for row in df[cols].itertuples(index=False):
            lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return csv_path