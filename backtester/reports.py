from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .engine import BacktestResult


@dataclass(frozen=True)
class ReportWriter:
    out_dir: Path = Path("output")

    def write(self, result: BacktestResult) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(self.out_dir / "trades.csv", index=False)
        result.daily_mtm.to_csv(self.out_dir / "daily_mtm.csv", index=False)

        if getattr(result, "skipped_weeks", None) is not None:
            result.skipped_weeks.to_csv(self.out_dir / "skipped_weeks.csv", index=False)
