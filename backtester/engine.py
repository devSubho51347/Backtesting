from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from .breeze_client import BreezeClient
from .calendar import WeeklyExpiryCalendar
from .config import BacktestConfig
from .strategy import TradePlan, build_legs, round_to_step
from .timeutils import IST, combine_ist, ensure_ist


def _intrinsic_call(spot: float, strike: int) -> float:
    return max(float(spot) - float(strike), 0.0)


def _round_to_tick(x: float, tick: float = 0.05) -> float:
    if x <= 0:
        return 0.0
    return round(x / tick) * tick


def _price_option_open(
    *,
    option_5m: pd.DataFrame,
    spot_5m: pd.DataFrame,
    dt: datetime,
    strike: int,
    is_expiry_day: bool,
) -> float:
    """Price an option at a timestamp using candle open.

    If the option has no trade candle around `dt` (common on expiry morning for far OTM strikes),
    we fall back to intrinsic value *on expiry day only*.
    """

    try:
        return _get_open_at(option_5m, dt)
    except RuntimeError:
        if not is_expiry_day:
            # Non-expiry days: widen to previous candle within the last ~1 trading day
            return _get_open_at(option_5m, dt, max_forward_minutes=120, max_backward_minutes=24 * 60)

        # Expiry day fallback: intrinsic based on spot at the same timestamp
        spot = _get_open_at(spot_5m, dt, max_forward_minutes=5, max_backward_minutes=30)
        return _round_to_tick(_intrinsic_call(spot, strike))


def _get_open_at(
    df: pd.DataFrame,
    dt_ist: datetime,
    *,
    max_forward_minutes: int = 30,
    max_backward_minutes: int = 30,
) -> float:
    """Get candle open at/near a timestamp.

    For illiquid options, the exact candle can be missing. We therefore pick:
    1) exact timestamp if present
    2) nearest candle **after** target within `max_forward_minutes`
    3) else nearest candle **before** target within `max_backward_minutes`

    Data is expected to have `datetime` as local-naive IST.
    """

    if df.empty:
        raise RuntimeError("No data")

    target = ensure_ist(dt_ist).astimezone(IST).replace(tzinfo=None, second=0, microsecond=0)
    s = df.sort_values("datetime").set_index("datetime")

    # Exact
    if target in s.index:
        val = s.loc[target, "open"]
        if isinstance(val, pd.Series):
            val = float(val.iloc[-1])
        return float(val)

    idx = s.index
    # Next candle after
    pos = idx.searchsorted(target, side="left")
    if pos < len(idx):
        cand = idx[pos]
        if cand <= target + timedelta(minutes=max_forward_minutes):
            val = s.loc[cand, "open"]
            if isinstance(val, pd.Series):
                val = float(val.iloc[-1])
            return float(val)

    # Previous candle before
    pos2 = idx.searchsorted(target, side="right") - 1
    if pos2 >= 0:
        cand = idx[pos2]
        if cand >= target - timedelta(minutes=max_backward_minutes):
            val = s.loc[cand, "open"]
            if isinstance(val, pd.Series):
                val = float(val.iloc[-1])
            return float(val)

    raise RuntimeError(f"Missing candles around {target} (+{max_forward_minutes}m/-{max_backward_minutes}m)")


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    daily_mtm: pd.DataFrame


@dataclass
class _TradeSim:
    plan: TradePlan
    entry_prices: dict[int, float]
    exit_prices: dict[int, float]
    realized_pnl: float
    leg_dfs: dict[int, pd.DataFrame]
    spot_df: pd.DataFrame

    def mtm_pnl_at(self, mark_dt: datetime) -> float:
        total = 0.0
        is_expiry_day = (mark_dt.date() == self.plan.option_expiry_date)
        for leg in self.plan.legs:
            p = _price_option_open(
                option_5m=self.leg_dfs[leg.strike],
                spot_5m=self.spot_df,
                dt=mark_dt,
                strike=leg.strike,
                is_expiry_day=is_expiry_day,
            )
            total += leg.qty * (p - self.entry_prices[leg.strike])
        return total


@dataclass
class BacktestEngine:
    client: BreezeClient
    cfg: BacktestConfig

    def run(self, start: date, end: date) -> BacktestResult:
        # 1) Load spot data once (needed for trading day inference + ATM).
        #    Include full range because we mark MTM daily and need Feb data for exits.
        # Also include enough lookback so we can adjust early expiries to the
        # previous trading day (e.g., Jan-02 expiry adjusted to Dec-31).
        spot_from = combine_ist(start, self.cfg.exit_time) - timedelta(days=30)
        spot_to = combine_ist(end, self.cfg.daily_mtm_time) + timedelta(days=1)
        spot = self.client.get_spot_ohlc_5m(spot_from, spot_to)
        if spot.empty:
            raise RuntimeError("Spot data empty for requested range")

        # Spot trading days (local-naive IST dates)
        spot_dates = pd.to_datetime(spot["datetime"]).dt.date
        trading_days = sorted(set(spot_dates.unique().tolist()))

        # 2) Build adjusted weekly expiry calendar
        cal = WeeklyExpiryCalendar(self.cfg)
        expiries = cal.adjusted_weekly_expiries(start, end, spot)
        if len(expiries) < 2:
            raise RuntimeError("Need at least 2 expiries to form next-expiry trades")

        # 3) Entry expiries are those in Jan 2025 (based on user's spec)
        entry_expiries = [d for d in expiries if d.month == 1 and d.year == 2025]
        if not entry_expiries:
            raise RuntimeError("No Jan 2025 weekly expiries found in the computed range")

        plans: list[TradePlan] = []
        for entry_date in entry_expiries:
            # next expiry is next element in adjusted list
            idx = expiries.index(entry_date)
            if idx + 1 >= len(expiries):
                continue
            next_exp = expiries[idx + 1]

            entry_dt = combine_ist(entry_date, self.cfg.entry_time)
            exit_dt = combine_ist(next_exp, self.cfg.exit_time)

            # ATM based on spot open at 09:45
            spot_entry_open = _get_open_at(spot, entry_dt)
            atm = round_to_step(spot_entry_open, self.cfg.strike_step)
            legs = build_legs(self.cfg, atm)
            trade_id = f"{entry_date.isoformat()}_{next_exp.isoformat()}_{atm}"
            plans.append(
                TradePlan(
                    trade_id=trade_id,
                    entry_date=entry_date,
                    entry_dt=entry_dt,
                    exit_dt=exit_dt,
                    option_expiry_date=next_exp,
                    atm_strike=atm,
                    legs=legs,
                )
            )

        # 4) Simulate each trade (fetch data, compute entry/exit and realized PnL)
        sims: list[_TradeSim] = []
        trades_rows: list[dict] = []

        for plan in plans:
            expiry_dt = combine_ist(plan.option_expiry_date, datetime.min.time())

            leg_dfs: dict[int, pd.DataFrame] = {}
            for leg in plan.legs:
                leg_dfs[leg.strike] = self.client.get_option_ohlc_5m(
                    from_ist=plan.entry_dt - timedelta(minutes=15),
                    # For expiry day, some strikes can be illiquid later in the day;
                    # we only need a reliable fill around 09:30.
                    to_ist=plan.exit_dt + timedelta(minutes=90),
                    expiry_ist=expiry_dt,
                    strike=leg.strike,
                )

            entry_prices = {
                leg.strike: _price_option_open(
                    option_5m=leg_dfs[leg.strike],
                    spot_5m=spot,
                    dt=plan.entry_dt,
                    strike=leg.strike,
                    is_expiry_day=False,
                )
                for leg in plan.legs
            }
            exit_prices = {
                leg.strike: _price_option_open(
                    option_5m=leg_dfs[leg.strike],
                    spot_5m=spot,
                    dt=plan.exit_dt,
                    strike=leg.strike,
                    is_expiry_day=True,
                )
                for leg in plan.legs
            }

            realized = 0.0
            for leg in plan.legs:
                ep = entry_prices[leg.strike]
                xp = exit_prices[leg.strike]
                pnl = leg.qty * (xp - ep)
                realized += pnl
                trades_rows.append(
                    {
                        "trade_id": plan.trade_id,
                        "entry_date": plan.entry_date.isoformat(),
                        "option_expiry": plan.option_expiry_date.isoformat(),
                        "entry_dt": ensure_ist(plan.entry_dt).isoformat(),
                        "exit_dt": ensure_ist(plan.exit_dt).isoformat(),
                        "atm_strike": plan.atm_strike,
                        "strike": leg.strike,
                        "qty": leg.qty,
                        "entry_open": ep,
                        "exit_open": xp,
                        "leg_pnl": pnl,
                    }
                )
            trades_rows.append(
                {
                    "trade_id": plan.trade_id,
                    "entry_date": plan.entry_date.isoformat(),
                    "option_expiry": plan.option_expiry_date.isoformat(),
                    "entry_dt": ensure_ist(plan.entry_dt).isoformat(),
                    "exit_dt": ensure_ist(plan.exit_dt).isoformat(),
                    "atm_strike": plan.atm_strike,
                    "strike": "ALL",
                    "qty": "",
                    "entry_open": "",
                    "exit_open": "",
                    "leg_pnl": realized,
                }
            )

            sims.append(
                _TradeSim(
                    plan=plan,
                    entry_prices=entry_prices,
                    exit_prices=exit_prices,
                    realized_pnl=realized,
                    leg_dfs=leg_dfs,
                    spot_df=spot,
                )
            )

        trades_df = pd.DataFrame(trades_rows)

        # 5) Portfolio daily MTM @ 15:25:
        #    portfolio_pnl(date) = realized_pnl(of trades exited before mark) + mtm(of trades open at mark)
        if not sims:
            return BacktestResult(trades=trades_df, daily_mtm=pd.DataFrame())

        first_day = min(sim.plan.entry_dt.date() for sim in sims)
        last_day = max(sim.plan.exit_dt.date() for sim in sims)
        relevant_days = [d for d in trading_days if first_day <= d <= last_day]

        daily_rows: list[dict] = []
        prev_val = 0.0
        for d in relevant_days:
            mark_dt = combine_ist(d, self.cfg.daily_mtm_time)

            realized = 0.0
            open_mtm = 0.0
            for sim in sims:
                if sim.plan.exit_dt <= mark_dt:
                    realized += sim.realized_pnl
                elif sim.plan.entry_dt <= mark_dt < sim.plan.exit_dt:
                    open_mtm += sim.mtm_pnl_at(mark_dt)

            val = realized + open_mtm
            daily_rows.append(
                {
                    "date": d.isoformat(),
                    "mark_dt": ensure_ist(mark_dt).isoformat(),
                    "portfolio_mtm_pnl": val,
                    "daily_pnl_change": val - prev_val,
                    "cumulative_pnl": val,
                }
            )
            prev_val = val

        daily_df = pd.DataFrame(daily_rows)
        return BacktestResult(trades=trades_df, daily_mtm=daily_df)
