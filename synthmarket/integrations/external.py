"""Optional adapters for external research backtesting engines (never live trading)."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ..validation.ohlc import validate_ohlcv


def _bars(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("Provide one asset/path with unique DatetimeIndex timestamps.")
    if not frame.index.is_monotonic_increasing or frame.index.hasnans:
        raise ValueError("Bar timestamps must be chronological and nonmissing.")
    validate_ohlcv(frame, raise_on_error=True)
    return frame[["Open", "High", "Low", "Close", "Volume"]]


def write_lean_daily_equity(frame: pd.DataFrame, root: Path, ticker: str) -> Path:
    """Write one synthetic path as US-equity daily trade bars (local session dates).

    The caller must supply exchange session dates and separately configure LEAN's
    symbol/security master, calendar, adjustment mode and synthetic data directory.
    Never mix synthetic files into a real market data folder.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,30}", ticker) or ticker in {".", ".."}:
        raise ValueError("Invalid ticker.")
    ticker = ticker.lower()
    frame = _bars(frame)
    # Daily dates are session labels, not UTC close timestamps.
    if frame.index.tz is not None or not (frame.index == frame.index.normalize()).all():
        raise ValueError("LEAN daily export requires timezone-naive midnight US session labels.")
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    for timestamp, row in frame.iterrows():
        prices = [int(round(float(row[c]) * 10000)) for c in ("Open", "High", "Low", "Close")]
        if min(prices) <= 0:
            raise ValueError("Price rounds to zero at LEAN's four-decimal precision.")
        writer.writerow([timestamp.strftime("%Y%m%d 00:00"), *prices, int(round(row.Volume))])
    path = Path(root) / "equity" / "usa" / "daily" / f"{ticker}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not overwrite an existing dataset.
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr(f"{ticker}.csv", rows.getvalue())
    return path


def to_nautilus_bars(frame: pd.DataFrame, bar_type: Any, instrument: Any) -> list[Any]:
    """Convert one path to native Nautilus bars using explicit UTC close timestamps."""
    frame = _bars(frame)
    if frame.index.tz is None:
        raise ValueError("Nautilus requires timezone-aware bar-close timestamps, not session labels.")
    try:
        from nautilus_trader.model import Bar, Price, Quantity
    except ImportError as exc:
        raise ImportError("Install NautilusTrader separately for its native Bar adapter.") from exc
    output = []
    for timestamp, row in frame.iterrows():
        prices = {key.lower(): Price(float(row[key]), precision=instrument.price_precision)
                  for key in ("Open", "High", "Low", "Close")}
        if not np.isfinite(float(row.Volume)):
            raise ValueError("Volume must be finite.")
        output.append(Bar(
            bar_type=bar_type, **prices,
            volume=Quantity(float(row.Volume), precision=instrument.size_precision),
            ts_event=int(timestamp.value), ts_init=int(timestamp.value),
        ))
    return output
