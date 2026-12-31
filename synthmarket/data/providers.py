"""Opt-in data-provider adapters; credentials and licenses stay with the caller."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..validation.ohlc import validate_ohlcv
from .catalog import DatasetCatalog
from .versioning import DatasetManifest


def snapshot_openbb_equity(
    catalog: DatasetCatalog, *, symbol: str, provider: str, start_date: str, end_date: str,
    license: str, adjustment: str, calendar: str, client: Any = None,
) -> DatasetManifest:
    """Load one equity via the selected OpenBB provider into an immutable snapshot.

    Provider-specific adjustment configuration is not inferred; the caller must
    verify its actual behavior and label it accordingly. No credentials are stored.
    """
    if not all(isinstance(v, str) and v.strip() for v in
               (symbol, provider, start_date, end_date, license, adjustment, calendar)):
        raise ValueError("Symbol, provider, dates, calendar, adjustment and license are required.")
    if "," in symbol:
        raise ValueError("One equity per snapshot.")
    if client is None:
        try:
            from openbb import obb
        except ImportError as exc:
            raise ImportError("Install OpenBB and an authorized provider separately.") from exc
        client = obb
    frame = client.equity.price.historical(
        symbol=symbol, provider=provider, start_date=start_date, end_date=end_date,
    ).to_df()
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Provider did not return historical rows.")
    frame = frame.copy()
    if "date" in frame.columns:
        frame = frame.set_index("date")
    frame.index = pd.to_datetime(frame.index, errors="raise")
    frame = frame.rename(columns={str(c): str(c).title() for c in frame.columns})
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Provider returned duplicate dates.")
    validate_ohlcv(frame, raise_on_error=True)
    return catalog.save(
        frame, dataset_id=symbol, source=f"OpenBB:{provider}", calendar=calendar,
        adjustment=adjustment, license=license, parameters={"start_date": start_date, "end_date": end_date},
    )
