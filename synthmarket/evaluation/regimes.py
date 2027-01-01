"""Simple, deterministic market-regime diagnostics for generated paths."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def volatility_thresholds(returns: pd.Series, quantiles: tuple[float, float] = (0.33, 0.66)) -> tuple[float, float]:
    """Fit rolling-volatility thresholds on training returns only."""
    if not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Regime quantiles must be ordered within [0, 1].")
    if returns.replace([np.inf, -np.inf], np.nan).count() < 9:
        raise ValueError("At least 9 finite returns are required for regime classification.")
    rolling = returns.astype(float).replace([np.inf, -np.inf], np.nan).rolling(21, min_periods=5).std()
    low, high = rolling.dropna().quantile(list(quantiles)).tolist()
    return float(low), float(high)


def classify_volatility_regimes(
    returns: pd.Series,
    quantiles: tuple[float, float] = (0.33, 0.66),
    *,
    thresholds: tuple[float, float] | None = None,
) -> pd.Series:
    """Label observations using fixed training thresholds when supplied.

    Equal thresholds are legitimate (e.g., flat series). A tie is assigned
    to the low regime and the empty medium regime remains empty.
    """
    if thresholds is None:
        thresholds = volatility_thresholds(returns, quantiles)
    low, high = thresholds
    if not np.isfinite([low, high]).all() or not 0 <= low <= high:
        raise ValueError("Volatility thresholds must be finite and ordered.")
    rolling = returns.astype(float).replace([np.inf, -np.inf], np.nan).rolling(21, min_periods=5).std()
    labels = pd.Series(pd.NA, index=returns.index, dtype="string")
    labels.loc[rolling <= low] = "low_vol"
    labels.loc[(rolling > low) & (rolling <= high)] = "medium_vol"
    labels.loc[rolling > high] = "high_vol"
    return labels


def transition_matrix(labels: pd.Series) -> pd.DataFrame:
    """Compute a row-normalized regime transition matrix."""

    sequence = labels.astype("string").tolist()
    if labels.count() < 2:
        raise ValueError("At least two regime labels are required.")
    states = sorted(set(labels.dropna().astype(str)))
    counts = pd.DataFrame(0.0, index=states, columns=states)
    for current, nxt in zip(sequence, sequence[1:], strict=False):
        if pd.notna(current) and pd.notna(nxt):
            counts.loc[current, nxt] += 1.0
    totals = counts.sum(axis=1).replace(0.0, np.nan)
    return counts.div(totals, axis=0).fillna(0.0)


def regime_report(close: pd.Series) -> dict[str, Any]:
    """Return regime frequencies and transition probabilities for a price series."""

    returns = np.log(close.astype(float) / close.astype(float).shift(1)).dropna()
    labels = classify_volatility_regimes(returns)
    distribution = labels.value_counts(normalize=True, dropna=True).to_dict()
    matrix = transition_matrix(labels)
    return {
        "distribution": {str(k): float(v) for k, v in distribution.items()},
        "transition_matrix": matrix.to_dict(orient="index"),
    }
