from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pytz


IST = pytz.timezone("Asia/Kolkata")
UTC = pytz.UTC


def combine_ist(d: date, t: time) -> datetime:
    """Create a timezone-aware IST datetime."""

    return IST.localize(datetime(d.year, d.month, d.day, t.hour, t.minute, t.second))


def to_utc_z(dt_ist: datetime) -> str:
    """Convert IST dt to a Breeze-friendly UTC ISO string with Z.

    Breeze endpoints commonly accept `YYYY-MM-DDTHH:MM:SS.000Z`.
    """

    dt_utc = dt_ist.astimezone(UTC)
    # milliseconds fixed to .000Z
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def ensure_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return IST.localize(dt)
    return dt.astimezone(IST)


def floor_to_5m(dt: datetime) -> datetime:
    dt = ensure_ist(dt)
    minute = (dt.minute // 5) * 5
    return dt.replace(minute=minute, second=0, microsecond=0)


def date_range(d0: date, d1: date) -> list[date]:
    out: list[date] = []
    d = d0
    while d <= d1:
        out.append(d)
        d += timedelta(days=1)
    return out
