# NIFTY Options Backtest (ICICI Breeze)

Backtest for the strategy you described:

- Entry **09:45** on the **weekly expiry day** (adjusted for holidays)
- Trade **next weekly expiry** contracts
- Legs (calls):
  - +1  (ATM + 200) CE
  - -3  (ATM + 400) CE
  - +2  (ATM + 600) CE
- Exit **09:30** on the **next weekly expiry day**
- Candle timeframe: **5 minutes**
- Prices/fills: **candle open**
- Daily MTM marking: **15:25 candle open**
- Costs: ignored

## Setup

1) Create a virtualenv (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Create a `.env` (do **not** commit it):

```ini
BREEZE_API_KEY=...
BREEZE_API_SECRET=...
BREEZE_SESSION_TOKEN=...
```

## Run

```powershell
python -m backtester run --start 2025-01-01 --end 2025-02-06
```

### Strategy B (post Sep-2025 Tuesday weekly expiry)

```powershell
python -m backtester run --strategy B --start 2025-09-01 --end 2025-10-31 --out output_b
```

Additional output:

- `output_b/skipped_weeks.csv` – weeks where no trade was taken and the reason

Outputs:

- `output/trades.csv`
- `output/daily_mtm.csv`

## Notes / assumptions

- ATM strike is chosen from **NIFTY spot** at the **09:45** candle open, rounded to nearest **50**.
- Quantities are treated as **1 unit** (no lot-size multiplier).
- Weekly expiry is assumed to be Thursday, adjusted to the **previous trading day** if Thursday is a holiday.
