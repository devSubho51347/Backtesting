from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from .config import BacktestConfig, load_credentials, parse_iso_date
from .breeze_client import BreezeClient
from .engine import BacktestEngine
from .reports import ReportWriter


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="backtester")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run the backtest")
    run.add_argument(
        "--strategy",
        default="A",
        choices=["A", "B"],
        help="Strategy to run. A=call ratio spread (legacy). B=Tuesday expiry put-sell + hedge.",
    )
    run.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    run.add_argument("--end", required=False, help="End date YYYY-MM-DD (default: today)")
    run.add_argument("--out", default="output", help="Output directory")

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "run":
        start = parse_iso_date(args.start)
        if args.end:
            end = parse_iso_date(args.end)
        else:
            end = date.today()

        # Strategy-specific calendar defaults
        if args.strategy == "A":
            cfg = BacktestConfig(weekly_expiry_weekday=3)  # Thu
        else:
            cfg = BacktestConfig(weekly_expiry_weekday=1)  # Tue

        creds = load_credentials()
        client = BreezeClient(creds=creds, cfg=cfg)
        engine = BacktestEngine(client=client, cfg=cfg)
        result = engine.run(start=start, end=end) if args.strategy == "A" else engine.run_strategy_b(start=start, end=end)
        ReportWriter(out_dir=Path(args.out)).write(result)
        print(f"Wrote: {args.out}/trades.csv")
        print(f"Wrote: {args.out}/daily_mtm.csv")
        if getattr(result, "skipped_weeks", None) is not None:
            print(f"Wrote: {args.out}/skipped_weeks.csv")
        return 0

    raise RuntimeError("unreachable")
