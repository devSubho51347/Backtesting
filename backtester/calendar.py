from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from .config import BacktestConfig
 


@dataclass
class WeeklyExpiryCalendar:
    cfg: BacktestConfig

    def weekly_expiry_weekday(self) -> int:
        return int(self.cfg.weekly_expiry_weekday)

    def adjusted_weekly_expiries(
        self,
        start: date,
        end: date,
        spot_5m: pd.DataFrame,
    ) -> list[date]:
        """Return weekly expiry dates (Thu) adjusted for holidays to previous trading day.

        We use spot 5m data to infer which days are trading days.
        """

        if spot_5m.empty:
            raise RuntimeError("Spot data is empty; cannot infer trading days")

        # spot_5m datetime is local-naive in IST (see breeze_client)
        dates = pd.to_datetime(spot_5m["datetime"]).dt.date
        trading_days = set(dates.unique().tolist())

        # find all weekly expiry weekdays in [start, end]
        expiries: list[date] = []
        d = start
        while d <= end:
            if d.weekday() == self.weekly_expiry_weekday():
                expiries.append(d)
            d += timedelta(days=1)

        adjusted: list[date] = []
        for th in expiries:
            d2 = th
            while d2 not in trading_days and d2 >= start - timedelta(days=7):
                d2 -= timedelta(days=1)
            if d2 not in trading_days:
                raise RuntimeError(f"Could not adjust expiry for {th}; no trading day found")
            adjusted.append(d2)

        adjusted = sorted(set(adjusted))
        return adjusted
