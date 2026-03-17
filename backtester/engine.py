from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from .breeze_client import BreezeClient
from .calendar import WeeklyExpiryCalendar
from .config import BacktestConfig
from .strategy import Leg, TradePlan, build_legs, round_to_step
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
    skipped_weeks: pd.DataFrame | None = None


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
        """Strategy A (legacy): call ratio spread entered on weekly expiry day 09:45, exit next expiry 09:30."""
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

        # 3) Entry expiries are those in Jan 2025 (based on original user's spec)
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

    # -------------------------
    # Strategy B (post-Sep-2025)
    # -------------------------

    def run_strategy_b(self, start: date, end: date) -> BacktestResult:
        """Strategy B: Tue weekly expiry.

        - Entry 15:15 on weekly expiry day.
        - Sell 1 PUT for next expiry, OTM (strike <= spot-200), premium in [40,50] closest to 45.
        - Hedge: buy 2 PUT for next-to-next expiry, OTM (strike <= spot-200), premium in [20,25] closest to 22.5.
        - Exit 15:15 on same-week Friday.
        - Daily MTM marked 15:25.
        """

        cfg = self.cfg

        # Load spot data (lookback for holiday-adjustment) and keep trading-day list.
        spot_from = combine_ist(start, cfg.strategy_b_entry_time) - timedelta(days=30)
        spot_to = combine_ist(end, cfg.daily_mtm_time) + timedelta(days=2)
        spot = self.client.get_spot_ohlc_5m(spot_from, spot_to)
        if spot.empty:
            raise RuntimeError("Spot data empty for requested range")

        spot_dates = pd.to_datetime(spot["datetime"]).dt.date
        trading_days = sorted(set(spot_dates.unique().tolist()))

        cal = WeeklyExpiryCalendar(cfg)
        expiries = cal.adjusted_weekly_expiries(start, end, spot)
        if len(expiries) < 3:
            return BacktestResult(trades=pd.DataFrame(), daily_mtm=pd.DataFrame(), skipped_weeks=pd.DataFrame())

        skipped_rows: list[dict] = []
        trades_rows: list[dict] = []
        sims: list[_TradeSim] = []

        # Predefine output schemas so CSVs have headers even when empty
        trades_columns = [
            "strategy",
            "trade_id",
            "entry_expiry",
            "entry_dt",
            "exit_dt",
            "short_expiry",
            "hedge_expiry",
            "spot_at_entry",
            "leg",
            "right",
            "strike",
            "qty",
            "entry_open",
            "exit_open",
            "leg_pnl",
        ]
        daily_columns = ["date", "mark_dt", "portfolio_mtm_pnl", "daily_pnl_change", "cumulative_pnl"]
        skipped_columns = [
            "entry_expiry",
            "entry_dt",
            "next_expiry",
            "next2_expiry",
            "spot_at_entry",
            "status",
            "reason",
            "short_strike",
            "short_entry_premium",
            "hedge_strike",
            "hedge_entry_premium",
        ]

        def _exit_date_for_entry(entry_expiry: date) -> date | None:
            # Exit is same-week Friday after entry.
            # Compute the Friday of the entry week.
            delta = (cfg.strategy_b_exit_weekday - entry_expiry.weekday()) % 7
            if delta == 0:
                delta = 7
            exit_d = entry_expiry + timedelta(days=delta)
            # ensure within range
            return exit_d if exit_d <= end + timedelta(days=14) else None

        for i in range(0, len(expiries) - 2):
            entry_exp = expiries[i]
            next_exp = expiries[i + 1]
            next2_exp = expiries[i + 2]

            entry_dt = combine_ist(entry_exp, cfg.strategy_b_entry_time)
            exit_d = _exit_date_for_entry(entry_exp)
            if exit_d is None:
                continue
            exit_dt = combine_ist(exit_d, cfg.strategy_b_exit_time)

            # Skip if entry is before backtest start or after end
            if entry_exp < start or entry_exp > end:
                continue

            # Spot at entry
            try:
                spot_entry = _get_open_at(spot, entry_dt, max_forward_minutes=10, max_backward_minutes=10)
            except Exception:
                skipped_rows.append(
                    {
                        "entry_expiry": entry_exp.isoformat(),
                        "entry_dt": ensure_ist(entry_dt).isoformat(),
                        "next_expiry": next_exp.isoformat(),
                        "next2_expiry": next2_exp.isoformat(),
                        "spot_at_entry": None,
                        "status": "SKIPPED",
                        "reason": "MISSING_SPOT_CANDLE_1515",
                    }
                )
                continue

            # Strike candidates: <= spot-buffer, down to scan width
            upper = round_to_step(spot_entry - cfg.strategy_b_otm_buffer, cfg.strike_step)
            lower = upper - cfg.strategy_b_scan_width
            strikes = list(range(int(upper), int(lower) - 1, -int(cfg.strike_step)))

            # To choose strikes, we need option premium at entry time. We fetch a small window around entry.
            # Keep it small to reduce API calls; we can use chunk_days=1.
            win_from = entry_dt - timedelta(minutes=15)
            win_to = entry_dt + timedelta(minutes=15)

            short_candidates: list[tuple[int, float]] = []  # (strike, premium)
            hedge_candidates: list[tuple[int, float]] = []

            for strike in strikes:
                opt_next = self.client.get_option_ohlc_5m(
                    from_ist=win_from,
                    to_ist=win_to,
                    expiry_ist=combine_ist(next_exp, datetime.min.time()),
                    strike=strike,
                    right="put",
                    chunk_days=1,
                )
                if not opt_next.empty:
                    try:
                        prem = _get_open_at(opt_next, entry_dt, max_forward_minutes=10, max_backward_minutes=10)
                        if cfg.strategy_b_short_premium_low <= prem <= cfg.strategy_b_short_premium_high:
                            short_candidates.append((strike, float(prem)))
                    except Exception:
                        pass

                opt_next2 = self.client.get_option_ohlc_5m(
                    from_ist=win_from,
                    to_ist=win_to,
                    expiry_ist=combine_ist(next2_exp, datetime.min.time()),
                    strike=strike,
                    right="put",
                    chunk_days=1,
                )
                if not opt_next2.empty:
                    try:
                        prem2 = _get_open_at(opt_next2, entry_dt, max_forward_minutes=10, max_backward_minutes=10)
                        if cfg.strategy_b_hedge_premium_low <= prem2 <= cfg.strategy_b_hedge_premium_high:
                            hedge_candidates.append((strike, float(prem2)))
                    except Exception:
                        pass

            if not short_candidates:
                skipped_rows.append(
                    {
                        "entry_expiry": entry_exp.isoformat(),
                        "entry_dt": ensure_ist(entry_dt).isoformat(),
                        "next_expiry": next_exp.isoformat(),
                        "next2_expiry": next2_exp.isoformat(),
                        "spot_at_entry": float(spot_entry),
                        "status": "SKIPPED",
                        "reason": "NO_SHORT_PUT_IN_40_50",
                    }
                )
                continue

            if not hedge_candidates:
                skipped_rows.append(
                    {
                        "entry_expiry": entry_exp.isoformat(),
                        "entry_dt": ensure_ist(entry_dt).isoformat(),
                        "next_expiry": next_exp.isoformat(),
                        "next2_expiry": next2_exp.isoformat(),
                        "spot_at_entry": float(spot_entry),
                        "status": "SKIPPED",
                        "reason": "NO_HEDGE_PUT_IN_20_25",
                    }
                )
                continue

            # Choose closest-to-mid premiums
            short_strike, short_prem = min(short_candidates, key=lambda x: abs(x[1] - cfg.strategy_b_short_premium_mid))
            hedge_strike, hedge_prem = min(hedge_candidates, key=lambda x: abs(x[1] - cfg.strategy_b_hedge_premium_mid))

            # Now fetch full data ranges for MTM + exit pricing.
            full_from = entry_dt - timedelta(minutes=15)
            full_to = exit_dt + timedelta(minutes=30)

            short_df = self.client.get_option_ohlc_5m(
                from_ist=full_from,
                to_ist=full_to,
                expiry_ist=combine_ist(next_exp, datetime.min.time()),
                strike=short_strike,
                right="put",
            )
            hedge_df = self.client.get_option_ohlc_5m(
                from_ist=full_from,
                to_ist=full_to,
                expiry_ist=combine_ist(next2_exp, datetime.min.time()),
                strike=hedge_strike,
                right="put",
            )

            # Entry/exit prices
            short_entry = _get_open_at(short_df, entry_dt, max_forward_minutes=10, max_backward_minutes=10)
            hedge_entry = _get_open_at(hedge_df, entry_dt, max_forward_minutes=10, max_backward_minutes=10)

            # Exit (Friday) can be illiquid; accept nearest within wider window
            short_exit = _get_open_at(short_df, exit_dt, max_forward_minutes=60, max_backward_minutes=24 * 60)
            hedge_exit = _get_open_at(hedge_df, exit_dt, max_forward_minutes=60, max_backward_minutes=24 * 60)

            legs = (
                Leg(strike=short_strike, qty=-1),
                Leg(strike=hedge_strike, qty=2),
            )
            trade_id = f"B_{entry_exp.isoformat()}_{next_exp.isoformat()}_{short_strike}_{next2_exp.isoformat()}_{hedge_strike}"

            entry_prices = {short_strike: float(short_entry), hedge_strike: float(hedge_entry)}
            exit_prices = {short_strike: float(short_exit), hedge_strike: float(hedge_exit)}
            realized = (-1) * (short_exit - short_entry) + 2 * (hedge_exit - hedge_entry)

            # trades rows (one per leg + ALL)
            trades_rows.append(
                {
                    "strategy": "B",
                    "trade_id": trade_id,
                    "entry_expiry": entry_exp.isoformat(),
                    "entry_dt": ensure_ist(entry_dt).isoformat(),
                    "exit_dt": ensure_ist(exit_dt).isoformat(),
                    "short_expiry": next_exp.isoformat(),
                    "hedge_expiry": next2_exp.isoformat(),
                    "spot_at_entry": float(spot_entry),
                    "leg": "SHORT_PUT",
                    "right": "put",
                    "strike": short_strike,
                    "qty": -1,
                    "entry_open": float(short_entry),
                    "exit_open": float(short_exit),
                    "leg_pnl": (-1) * (short_exit - short_entry),
                }
            )
            trades_rows.append(
                {
                    "strategy": "B",
                    "trade_id": trade_id,
                    "entry_expiry": entry_exp.isoformat(),
                    "entry_dt": ensure_ist(entry_dt).isoformat(),
                    "exit_dt": ensure_ist(exit_dt).isoformat(),
                    "short_expiry": next_exp.isoformat(),
                    "hedge_expiry": next2_exp.isoformat(),
                    "spot_at_entry": float(spot_entry),
                    "leg": "HEDGE_PUT",
                    "right": "put",
                    "strike": hedge_strike,
                    "qty": 2,
                    "entry_open": float(hedge_entry),
                    "exit_open": float(hedge_exit),
                    "leg_pnl": 2 * (hedge_exit - hedge_entry),
                }
            )
            trades_rows.append(
                {
                    "strategy": "B",
                    "trade_id": trade_id,
                    "entry_expiry": entry_exp.isoformat(),
                    "entry_dt": ensure_ist(entry_dt).isoformat(),
                    "exit_dt": ensure_ist(exit_dt).isoformat(),
                    "short_expiry": next_exp.isoformat(),
                    "hedge_expiry": next2_exp.isoformat(),
                    "spot_at_entry": float(spot_entry),
                    "leg": "ALL",
                    "right": "",
                    "strike": "ALL",
                    "qty": "",
                    "entry_open": "",
                    "exit_open": "",
                    "leg_pnl": float(realized),
                }
            )

            # Create a plan object for MTM logic
            plan = TradePlan(
                trade_id=trade_id,
                entry_date=entry_exp,
                entry_dt=entry_dt,
                exit_dt=exit_dt,
                option_expiry_date=next_exp,
                atm_strike=int(round_to_step(spot_entry, cfg.strike_step)),
                legs=legs,
            )

            sims.append(
                _TradeSim(
                    plan=plan,
                    entry_prices=entry_prices,
                    exit_prices=exit_prices,
                    realized_pnl=float(realized),
                    leg_dfs={short_strike: short_df, hedge_strike: hedge_df},
                    spot_df=spot,
                )
            )

            skipped_rows.append(
                {
                    "entry_expiry": entry_exp.isoformat(),
                    "entry_dt": ensure_ist(entry_dt).isoformat(),
                    "next_expiry": next_exp.isoformat(),
                    "next2_expiry": next2_exp.isoformat(),
                    "spot_at_entry": float(spot_entry),
                    "status": "TRADE_TAKEN",
                    "reason": "",
                    "short_strike": short_strike,
                    "short_entry_premium": float(short_entry),
                    "hedge_strike": hedge_strike,
                    "hedge_entry_premium": float(hedge_entry),
                }
            )

        trades_df = pd.DataFrame(trades_rows, columns=trades_columns)
        skipped_df = pd.DataFrame(skipped_rows, columns=skipped_columns)

        # Portfolio daily MTM same approach as strategy A
        if not sims:
            daily_df = pd.DataFrame([], columns=daily_columns)
            return BacktestResult(trades=trades_df, daily_mtm=daily_df, skipped_weeks=skipped_df)

        first_day = min(sim.plan.entry_dt.date() for sim in sims)
        last_day = max(sim.plan.exit_dt.date() for sim in sims)
        relevant_days = [d for d in trading_days if first_day <= d <= last_day]

        daily_rows: list[dict] = []
        prev_val = 0.0
        for d in relevant_days:
            mark_dt = combine_ist(d, cfg.daily_mtm_time)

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

        daily_df = pd.DataFrame(daily_rows, columns=daily_columns)
        return BacktestResult(trades=trades_df, daily_mtm=daily_df, skipped_weeks=skipped_df)
