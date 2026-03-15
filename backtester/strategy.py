from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from .config import BacktestConfig
from .timeutils import combine_ist


@dataclass(frozen=True)
class Leg:
    strike: int
    qty: int


@dataclass(frozen=True)
class TradePlan:
    trade_id: str
    entry_date: date
    entry_dt: datetime
    exit_dt: datetime
    option_expiry_date: date
    atm_strike: int
    legs: tuple[Leg, ...]


def round_to_step(x: float, step: int) -> int:
    return int(round(x / step) * step)


def build_legs(cfg: BacktestConfig, atm: int) -> tuple[Leg, ...]:
    return (
        Leg(strike=atm + cfg.offset_1, qty=cfg.qty_1),
        Leg(strike=atm + cfg.offset_2, qty=cfg.qty_2),
        Leg(strike=atm + cfg.offset_3, qty=cfg.qty_3),
    )
