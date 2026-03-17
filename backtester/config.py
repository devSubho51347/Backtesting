from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
import os
from pathlib import Path



@dataclass(frozen=True)
class BacktestConfig:
    # Times are local market time (Asia/Kolkata)
    entry_time: time = time(9, 45)
    exit_time: time = time(9, 30)
    daily_mtm_time: time = time(15, 25)
    interval: str = "5minute"

    # Weekly expiry calendar
    # weekday: Mon=0 ... Sun=6
    weekly_expiry_weekday: int = 3  # Thu (legacy)

    # Strategy
    strike_step: int = 50
    offset_1: int = 200
    offset_2: int = 400
    offset_3: int = 600

    qty_1: int = 1
    qty_2: int = -3
    qty_3: int = 2

    underlying_code: str = "NIFTY"
    # These exchange/product identifiers are Breeze-specific. If your account uses
    # different constants, adjust here.
    spot_exchange_code: str = "NSE"
    options_exchange_code: str = "NFO"
    options_product_type: str = "options"
    option_right: str = "call"

    # Strategy B (post-Sep-2025)
    strategy_b_entry_time: time = time(15, 15)
    strategy_b_exit_time: time = time(15, 15)
    strategy_b_exit_weekday: int = 4  # Fri

    strategy_b_otm_buffer: int = 200
    strategy_b_short_premium_low: float = 40.0
    strategy_b_short_premium_high: float = 50.0
    strategy_b_short_premium_mid: float = 45.0

    strategy_b_hedge_premium_low: float = 20.0
    strategy_b_hedge_premium_high: float = 25.0
    strategy_b_hedge_premium_mid: float = 22.5

    # strike scan depth below (spot - buffer)
    strategy_b_scan_width: int = 2000


@dataclass(frozen=True)
class BreezeCredentials:
    api_key: str
    api_secret: str
    session_token: str


def load_credentials() -> BreezeCredentials:
    """Loads Breeze creds from environment or a local `.env`.

    Note: We intentionally do *not* rely on `python-dotenv` parsing rules, because
    real-world keys can contain special characters that sometimes break strict
    dotenv parsers. This custom loader is forgiving and does not print secrets.

    Security: `.env` is gitignored.
    """

    def _maybe_load_env_file(path: Path) -> None:
        if not path.exists():
            return
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue

            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()

            # Strip optional quotes
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]

            # Do not override already-set env vars
            os.environ.setdefault(k, v)

    _maybe_load_env_file(Path(".env"))

    api_key = os.getenv("BREEZE_API_KEY")
    api_secret = os.getenv("BREEZE_API_SECRET")
    session_token = os.getenv("BREEZE_SESSION_TOKEN")

    missing = [k for k, v in {
        "BREEZE_API_KEY": api_key,
        "BREEZE_API_SECRET": api_secret,
        "BREEZE_SESSION_TOKEN": session_token,
    }.items() if not v]
    if missing:
        raise RuntimeError(
            "Missing Breeze credentials in environment: " + ", ".join(missing)
        )

    return BreezeCredentials(
        api_key=api_key.strip(),
        api_secret=api_secret.strip(),
        session_token=str(session_token).strip(),
    )


def parse_iso_date(value: str) -> date:
    y, m, d = value.split("-")
    return date(int(y), int(m), int(d))
