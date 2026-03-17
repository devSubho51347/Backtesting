from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd
from pandas.api.types import is_datetime64tz_dtype

from .cache import Cache
from .config import BacktestConfig, BreezeCredentials
from .timeutils import IST, ensure_ist, to_breeze_dt


class BreezeNotInstalledError(RuntimeError):
    pass


def _import_breeze():
    try:
        from breeze_connect import BreezeConnect  # type: ignore

        return BreezeConnect
    except Exception as e:  # pragma: no cover
        raise BreezeNotInstalledError(
            "breeze_connect is not installed. Run: pip install -r requirements.txt"
        ) from e


@dataclass
class BreezeClient:
    creds: BreezeCredentials
    cfg: BacktestConfig
    cache: Cache = Cache()

    def __post_init__(self) -> None:
        BreezeConnect = _import_breeze()
        self._breeze = BreezeConnect(api_key=self.creds.api_key)
        self._breeze.generate_session(
            api_secret=self.creds.api_secret,
            session_token=self.creds.session_token,
        )

    def _normalize_ohlc(self, raw: Any) -> pd.DataFrame:
        """Normalize Breeze historical response into a DataFrame.

        Expected columns: datetime, open, high, low, close, volume
        """

        if raw is None:
            raise RuntimeError("Empty response from Breeze")

        # Breeze often returns {'Status':200,'Success':[...]}.
        # Important: Success can be an empty list; we must not treat that as missing.
        if isinstance(raw, dict):
            if raw.get("Error"):
                raise RuntimeError(f"Breeze error: Status={raw.get('Status')} Error={raw.get('Error')}")

            if "Success" in raw:
                rows = raw["Success"]
            elif "success" in raw:
                rows = raw["success"]
            elif "data" in raw:
                rows = raw["data"]
            elif "result" in raw:
                rows = raw["result"]
            else:
                raise RuntimeError(f"Unexpected Breeze response keys: {list(raw.keys())}")
        else:
            rows = raw

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        # Normalize common Breeze column names
        rename_map = {
            "open_price": "open",
            "high_price": "high",
            "low_price": "low",
            "close_price": "close",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # common timestamp keys
        for ts_col in ["datetime", "date", "time", "timestamp"]:
            if ts_col in df.columns:
                df = df.rename(columns={ts_col: "datetime"})
                break

        if "datetime" not in df.columns:
            raise RuntimeError(f"No datetime column in Breeze response: {df.columns}")

        # Breeze sometimes returns timestamps without timezone (often already in IST),
        # and sometimes returns ISO strings with `Z`/offset.
        ts = pd.to_datetime(df["datetime"], errors="coerce")
        if is_datetime64tz_dtype(ts.dtype):
            # tz-aware -> convert to IST then drop tz (store as local-naive IST)
            ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
        else:
            # naive -> assume already IST
            ts = ts.dt.tz_localize(None)
        df["datetime"] = ts
        df = df.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")

        # numeric fields
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def _cached_fetch(self, cache_key: dict, fetch_fn) -> pd.DataFrame:
        path = self.cache.key_to_path(cache_key)
        if path.exists():
            try:
                return pd.read_csv(path, parse_dates=["datetime"])
            except Exception:
                # Corrupted/empty cache file (can happen if an earlier run crashed mid-write)
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass
        df = fetch_fn()
        df.to_csv(path, index=False)
        return df

    def get_spot_ohlc_5m(self, from_ist: datetime, to_ist: datetime) -> pd.DataFrame:
        return self._get_ohlc_chunked(
            kind="spot",
            from_ist=from_ist,
            to_ist=to_ist,
            extra_cache_key={
                "code": self.cfg.underlying_code,
                "exchange": self.cfg.spot_exchange_code,
                "product": "cash",
            },
            fetch_chunk=lambda f, t: self._normalize_ohlc(
                self._breeze.get_historical_data_v2(
                    interval=self.cfg.interval,
                    from_date=to_breeze_dt(f),
                    to_date=to_breeze_dt(t),
                    stock_code=self.cfg.underlying_code,
                    exchange_code=self.cfg.spot_exchange_code,
                    product_type="cash",
                )
            ),
        )

    def get_option_ohlc_5m(
        self,
        from_ist: datetime,
        to_ist: datetime,
        expiry_ist: datetime,
        strike: int,
        right: Optional[str] = None,
        *,
        chunk_days: int | None = None,
    ) -> pd.DataFrame:
        expiry_ist = ensure_ist(expiry_ist)
        expiry_date_str = expiry_ist.date().isoformat()  # Breeze expects YYYY-MM-DD
        right = right or self.cfg.option_right
        strike = int(strike)

        return self._get_ohlc_chunked(
            kind="option",
            from_ist=from_ist,
            to_ist=to_ist,
            extra_cache_key={
                "code": self.cfg.underlying_code,
                "exchange": self.cfg.options_exchange_code,
                "product": self.cfg.options_product_type,
                "right": right,
                "strike": strike,
                "expiry": expiry_date_str,
            },
            fetch_chunk=lambda f, t: self._normalize_ohlc(
                self._breeze.get_historical_data_v2(
                    interval=self.cfg.interval,
                    from_date=to_breeze_dt(f),
                    to_date=to_breeze_dt(t),
                    stock_code=self.cfg.underlying_code,
                    exchange_code=self.cfg.options_exchange_code,
                    product_type=self.cfg.options_product_type,
                    expiry_date=expiry_date_str,
                    right=right,
                    strike_price=str(strike),
                )
            ),
            chunk_days=chunk_days,
        )

    def _get_ohlc_chunked(
        self,
        *,
        kind: str,
        from_ist: datetime,
        to_ist: datetime,
        fetch_chunk,
        extra_cache_key: Optional[dict] = None,
        # Breeze's historical endpoint appears to cap rows per call (often ~375 for
        # 5-minute interval). To avoid silent truncation, we fetch in small chunks.
        # 3 calendar days usually stays safely below such caps.
        chunk_days: int | None = 3,
    ) -> pd.DataFrame:
        from_ist = ensure_ist(from_ist)
        to_ist = ensure_ist(to_ist)
        if to_ist <= from_ist:
            return pd.DataFrame()

        extra_cache_key = extra_cache_key or {}
        all_parts: list[pd.DataFrame] = []

        chunk_days = 3 if chunk_days is None else int(chunk_days)

        cursor = from_ist
        while cursor < to_ist:
            chunk_end = min(cursor + timedelta(days=chunk_days), to_ist)

            cache_key = {
                "schema": "v2",
                "kind": kind,
                "interval": self.cfg.interval,
                "from": to_breeze_dt(cursor),
                "to": to_breeze_dt(chunk_end),
                **extra_cache_key,
            }

            def _fetch():
                return fetch_chunk(cursor, chunk_end)

            part = self._cached_fetch(cache_key, _fetch)
            if not part.empty:
                all_parts.append(part)
            cursor = chunk_end

        if not all_parts:
            return pd.DataFrame()

        df = pd.concat(all_parts, ignore_index=True)
        if "datetime" in df.columns:
            df = df.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")
        return df
