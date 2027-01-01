"""Long-only portfolio stress simulation with auditable scenario loss attribution.

This module estimates empirical tail statistics of hypothetical scenarios, not
probabilities, recommendations or guarantees for future real markets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..scenarios import ScenarioConfig, generate_scenarios

_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
_REBALANCE_INTERVALS = {"daily": 1, "weekly": 5, "monthly": 21, "none": None, "buy-and-hold": None}


def _validate_number(name: str, value: float, minimum: float, maximum: float) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}.")
    return float(value)


def _prices(prices: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] < 1:
        raise ValueError("Provide a nonempty aligned table of asset close prices.")
    if len(prices) < 11:
        raise ValueError("At least eleven observations (ten returns) are required.")
    if (isinstance(prices.index, pd.MultiIndex) or not prices.index.is_unique
            or prices.index.hasnans or not prices.index.is_monotonic_increasing):
        raise ValueError("Price index must be strictly increasing, unique and non-missing.")
    assets = list(prices.columns)
    if any(not isinstance(name, str) or not name.strip() for name in assets) or len(set(assets)) != len(assets):
        raise ValueError("Asset names must be unique, non-empty strings.")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Close prices must be finite and strictly positive; align assets before analysis.")
    return assets, np.diff(np.log(values), axis=0)


def _weights(
    assets: list[str], weights: Mapping[str, float] | Sequence[float] | np.ndarray | None
) -> np.ndarray:
    if weights is None:
        return np.full(len(assets), 1.0 / len(assets))
    if isinstance(weights, Mapping):
        if set(weights) != set(assets):
            raise ValueError("Weight names must exactly match all asset names (including zero-weight assets).")
        raw = [weights[name] for name in assets]
    elif isinstance(weights, (Sequence, np.ndarray)) and not isinstance(weights, (str, bytes)):
        if isinstance(weights, np.ndarray) and weights.ndim != 1:
            raise ValueError("Provide one-dimensional ordered asset weights.")
        raw = list(weights)
    else:
        raise ValueError("Weights must be a named mapping or an ordered sequence.")
    if len(raw) != len(assets):
        raise ValueError("Provide one weight for every asset.")
    values = np.asarray([_validate_number("weight", value, 0.0, 1.0) for value in raw], dtype=float)
    if not np.isclose(values.sum(), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("Weights must sum to one (100%), not percentages.")
    # Normalize only round-off near 1, never materially change a user's weights.
    return values / values.sum()


def _quantiles(values: np.ndarray, axis: int | None = None) -> dict[str, Any]:
    return {
        f"p{round(q * 100):02d}": value.tolist()
        for q, value in zip(_QUANTILES, np.quantile(values, _QUANTILES, axis=axis), strict=True)
    }


def _tail_weights(losses: np.ndarray, confidence: float) -> tuple[float, np.ndarray, float]:
    """Exactly weight the worst (1-confidence)*N observations, including ties.

    VaR is the inverse empirical CDF quantile. Partial weights at a boundary
    are allocated equally across observations with exactly the same loss.
    """
    count = len(losses)
    mass = (1.0 - confidence) * count
    # Round near integer boundaries to avoid selecting a spurious partial path.
    if np.isclose(mass, round(mass), rtol=0, atol=1e-10) and round(mass) > 0:
        mass = float(round(mass))
    order = np.sort(losses)
    threshold = float(order[count - int(np.ceil(mass))])
    above = losses > threshold
    at = losses == threshold
    per_scenario = above.astype(float)
    remaining = max(0.0, mass - int(above.sum()))
    per_scenario[at] = remaining / int(at.sum())
    # Inverse empirical CDF VaR may differ from the worst tail's cutoff when
    # the tail includes a whole number of paths.
    var_index = min(count - 1, max(0, int(np.ceil(confidence * count - 1e-10)) - 1))
    return float(order[var_index]), per_scenario / mass, mass


def _rebalance(
    holdings: np.ndarray, weights: np.ndarray, rate: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact post-fee equity from self-financing reallocation.

    Fees are rate times gross absolute traded notional (both buys and sells).
    As costs reduce investable capital, target holdings are based on post-cost
    equity rather than simply subtracting an estimated fee from pre-fee NAV.
    """
    before = holdings.sum(axis=1)
    if rate:
        lo = before * (1.0 - 2.0 * rate)
        hi = before.copy()
        for _ in range(42):
            mid = (lo + hi) / 2.0
            cost = rate * np.abs(mid[:, None] * weights - holdings).sum(axis=1)
            excess = mid + cost - before
            hi = np.where(excess >= 0, mid, hi)
            lo = np.where(excess < 0, mid, lo)
        after = (hi + lo) / 2.0
    else:
        after = before
    allocations = after[:, None] * weights
    turnover_notional = np.abs(allocations - holdings).sum(axis=1)
    return allocations, turnover_notional / before, rate * turnover_notional


def _simulate(
    gross: np.ndarray, weights: np.ndarray, interval: int | None, rate: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths, horizon, assets = gross.shape
    holdings = np.broadcast_to(weights, (paths, assets)).copy()
    equity = np.ones((paths, horizon + 1), dtype=float)
    asset_pnl = np.zeros_like(holdings)
    costs = np.zeros(paths, dtype=float)
    turnover = np.zeros(paths, dtype=float)
    for bar in range(horizon):
        gains = holdings * (gross[:, bar] - 1.0)
        asset_pnl += gains
        holdings += gains
        if interval is not None and (bar + 1) % interval == 0 and bar + 1 < horizon:
            holdings, trade, fee = _rebalance(holdings, weights, rate)
            costs += fee
            turnover += trade
        equity[:, bar + 1] = holdings.sum(axis=1)
    if not all(np.isfinite(values).all() for values in (equity, asset_pnl, costs, turnover)):
        raise ValueError("Simulation exceeded the supported numerical range.")
    if (equity <= 0).any():
        raise ValueError("Simulation equity is outside the supported positive range.")
    return equity, asset_pnl, costs, turnover


def _summarize(
    assets: list[str],
    equity: np.ndarray,
    asset_pnl: np.ndarray,
    costs: np.ndarray,
    turnover: np.ndarray,
    confidence: float,
) -> tuple[dict[str, Any], np.ndarray]:
    returns = equity[:, -1] - 1.0
    losses = -returns
    var, tail_weights, tail_mass = _tail_weights(losses, confidence)
    expected_shortfall = float(tail_weights @ losses)
    components = {asset: float(value) for asset, value in zip(assets, -tail_weights @ asset_pnl, strict=True)}
    cost_component = float(tail_weights @ costs)
    attribution_error = float(sum(components.values()) + cost_component - expected_shortfall)
    peak = np.maximum.accumulate(equity, axis=1)
    drawdown = np.max(1.0 - equity / peak, axis=1)
    return {
        "equity_fan": _quantiles(equity, axis=0),
        "terminal_return": _quantiles(returns),
        "maximum_drawdown": _quantiles(drawdown),
        "loss_fraction": float(np.mean(losses > 0)),
        "var": var,
        "expected_shortfall": expected_shortfall,
        "tail_scenarios": int(np.count_nonzero(tail_weights > 0)),
        "tail_mass": tail_mass,
        "mean_turnover": float(turnover.mean()),
        "mean_cost": float(costs.mean()),
        "es_components": {"assets": components, "transaction_cost": cost_component, "total": expected_shortfall},
        "es_reconciliation_error": attribution_error,
    }, tail_weights


def _historical_diagnostics(
    assets: list[str], log_returns: np.ndarray, weights: np.ndarray
) -> tuple[list[list[float]], list[list[float | None]], list[dict[str, Any]], dict[str, Any]]:
    with np.errstate(over="ignore", invalid="ignore"):
        simple = np.expm1(log_returns)
        covariance = np.atleast_2d(np.cov(simple, rowvar=False, ddof=1))
        proxy = simple.mean(axis=1)
        proxy_variance = float(np.var(proxy, ddof=1))
    if not np.isfinite(covariance).all() or not np.isfinite(proxy_variance):
        raise ValueError("Calibration returns exceed the supported numerical range.")
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = covariance / denom
    correlation = [
        [float(np.clip(entry, -1.0, 1.0)) if np.isfinite(entry) else None for entry in row]
        for row in corr
    ]
    portfolio_variance = float(weights @ covariance @ weights)
    vol = np.sqrt(max(portfolio_variance, 0.0))
    vol_components = weights * (covariance @ weights) / vol if vol > 0 else np.zeros(len(assets))
    cross = covariance.mean(axis=1)
    exposures = [
        {
            "asset": asset,
            "weight": float(weights[i]),
            "volatility": float(std[i]),
            "volatility_component": float(vol_components[i]),
            "equal_weight_proxy_beta": float(cross[i] / proxy_variance) if proxy_variance > 0 else None,
        }
        for i, asset in enumerate(assets)
    ]
    history = {
        "per_bar_portfolio_volatility": float(vol),
        "volatility_component_sum": float(vol_components.sum()),
        "equal_weight_proxy_beta": (
            float(weights @ cross / proxy_variance) if proxy_variance > 0 else None
        ),
        "return_units": "simple returns per input observation; not annualized",
    }
    return covariance.tolist(), correlation, exposures, history


def portfolio_risk_report(
    prices: pd.DataFrame,
    *,
    weights: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    horizon: int = 30,
    n_paths: int = 100,
    seed: int = 42,
    confidence: float = 0.95,
    rebalance_frequency: str = "daily",
    cost_bps: float = 5.0,
    crash_fraction: float = 0.20,
) -> dict[str, Any]:
    """Stress a user-specified portfolio using historical joint blocks.

    Every input price row belongs to the explicit calibration period. No
    unseen holdout evaluation or real-market forecasting is implied. Initial
    equity is one; no borrowing, shorting, dividends or interest.
    """
    assets, log_returns = _prices(prices)
    target_weights = _weights(assets, weights)
    confidence = _validate_number("confidence", confidence, 0.5, 1.0)
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0.5 and 1.")
    cost_bps = _validate_number("cost_bps", cost_bps, 0.0, 500.0)
    if not isinstance(rebalance_frequency, str) or rebalance_frequency not in _REBALANCE_INTERVALS:
        raise ValueError("rebalance_frequency must be daily, weekly, monthly, none or buy-and-hold.")
    # The shared scenario generator validates horizon, paths, memory budget,
    # seed and crash bounds and supplies one joint sample used by both methods.
    config = ScenarioConfig(
        horizon=horizon,
        n_paths=n_paths,
        crash_fraction=crash_fraction,
        volatility_multiplier=1.0,
        crisis_correlation=0.0,
        liquidity_fraction=1.0,
        liquidation_bps=0.0,
        seed=seed,
    )
    scenarios = generate_scenarios(log_returns, config, weights=target_weights.tolist())
    interval = _REBALANCE_INTERVALS[rebalance_frequency]
    gross = np.exp(scenarios.log_returns)
    if not np.isfinite(gross).all() or (gross <= 0).any():
        raise ValueError("Scenario return exceeded the supported numerical range.")
    portfolio, _ = _summarize(
        assets,
        *_simulate(gross, target_weights, interval, cost_bps / 10_000),
        confidence,
    )
    hold, hold_tail = _summarize(assets, *_simulate(gross, target_weights, None, 0.0), confidence)

    covariance, correlation, exposures, history = _historical_diagnostics(assets, log_returns, target_weights)
    with np.errstate(over="ignore", invalid="ignore"):
        terminal_asset_return = np.expm1(scenarios.log_returns.sum(axis=1))
    if not np.isfinite(terminal_asset_return).all():
        raise ValueError("Scenario asset values exceeded the supported numerical range.")
    # The buy-and-hold loss is linear in initial weights, so fixed-tail asset
    # losses are empirical marginal ES (a subgradient at non-unique ties).
    # Dynamic rebalancing instead uses actual path-wise realized P&L attribution.
    marginal_es = -(hold_tail @ terminal_asset_return)
    for i, exposure in enumerate(exposures):
        exposure["buy_and_hold_marginal_es"] = float(marginal_es[i])
        exposure["buy_and_hold_component_es"] = float(target_weights[i] * marginal_es[i])
        exposure["scenario_terminal_return"] = _quantiles(terminal_asset_return[:, i])
    hhi = float(np.square(target_weights).sum())
    return {
        "assets": assets,
        "weights": {asset: float(weight) for asset, weight in zip(assets, target_weights, strict=True)},
        "config": {
            "horizon": int(horizon),
            "n_paths": int(n_paths),
            "seed": int(seed),
            "confidence": confidence,
            "rebalance_frequency": rebalance_frequency,
            "cost_bps": cost_bps,
            "crash_fraction": float(crash_fraction),
            "block_length": config.block_length,
        },
        "calibration": {
            "observations": len(prices),
            "returns": len(log_returns),
            "start": str(prices.index[0]),
            "end": str(prices.index[-1]),
            "eligible_blocks": int(scenarios.eligible_blocks),
            "scope": "all supplied rows are calibration; no holdout claim",
        },
        "concentration": {
            "herfindahl_index": hhi,
            "effective_asset_count": 1.0 / hhi,
            "largest_asset": assets[int(target_weights.argmax())],
            "largest_weight": float(target_weights.max()),
        },
        "correlation": correlation,
        "covariance": covariance,
        "asset_exposures": exposures,
        "historical": history,
        "portfolio": portfolio,
        "buy_and_hold": hold,
        "comparison": {
            "expected_shortfall_difference": portfolio["expected_shortfall"] - hold["expected_shortfall"],
            "median_return_difference": portfolio["terminal_return"]["p50"] - hold["terminal_return"]["p50"],
            "same_scenario_draws": True,
        },
        "assumptions": [
            "Joint contiguous-block bootstrap of supplied log returns; common cumulative hypothetical crash.",
            "Equal-weight asset-universe proxy is not an external factor or market benchmark.",
            "Historical covariance and volatility are descriptive per-bar simple-return statistics.",
            "Initial allocation is free. Rebalance after completed 1/5/21 input bars (not calendar weeks/months), "
            "excluding the terminal bar; costs are charged on total absolute buys and sells.",
            "No terminal liquidation, dividends, external flows or leverage; final values mark holdings to market.",
            "VaR/ES are signed empirical horizon losses; negative loss denotes gain. "
            "ES averages exactly the worst tail mass, sharing a fractional cutoff across ties.",
            "Portfolio ES components are additive realized asset P&L and fees within that same tail, "
            "not marginal changes to a dynamically rebalanced strategy.",
            "Buy-and-hold marginal ES is a fixed-tail subgradient; weights times marginal sum to its ES.",
            "Scenario tail frequencies are not future probabilities; small tail mass yields unstable estimates.",
        ],
    }
