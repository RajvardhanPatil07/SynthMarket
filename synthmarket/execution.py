"""Long-only, next-open execution simulation with explicit cash and share holdings.

Orders use the previous close's strategy signal; the prior completed bar's volume
is used as an estimate of available liquidity. This is a research fill model, not
a claim that an actual opening auction could execute the simulated orders.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data_utils import clean_ohlcv
from .strategies import StrategySpec, generate_strategy_signal, make_strategy_spec


@dataclass(frozen=True)
class ExecutionConfig:
    initial_cash: float = 10000.0
    fee_bps: float = 1.0
    spread_bps: float = 2.0
    slippage_bps: float = 2.0
    max_participation: float = 0.1
    weights: dict[str, float] | None = None
    rebalance_frequency: str = "daily"
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        if not np.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive.")
        costs = [self.fee_bps, self.spread_bps, self.slippage_bps]
        if not all(np.isfinite(cost) and 0 <= cost < 10000 for cost in costs):
            raise ValueError("costs must be finite and between 0 and 10000 bps (exclusive).")
        if self.spread_bps / 2 + self.slippage_bps >= 10000:
            raise ValueError("combined price impact must be less than 10000 bps.")
        if not np.isfinite(self.max_participation) or not 0 <= self.max_participation <= 1:
            raise ValueError("max_participation must be between zero and one.")
        if self.rebalance_frequency not in {"none", "daily", "weekly", "monthly"}:
            raise ValueError("invalid rebalance_frequency.")
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive.")
        if self.weights is not None:
            weights = list(self.weights.values())
            if not weights or not all(np.isfinite(w) and w >= 0 for w in weights) or sum(weights) <= 0:
                raise ValueError("weights must be finite, nonnegative and have a positive total.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionReport:
    config: ExecutionConfig
    per_path: pd.DataFrame
    equity_curves: pd.DataFrame
    aggregate: dict[str, float]
    fills: pd.DataFrame
    holdings: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        # ISO strings and nulls, not pandas Timestamp or NaN, for JSON clients.
        def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
            import json

            return json.loads(frame.reset_index().to_json(orient="records", date_format="iso"))

        return {
            "config": self.config.to_dict(),
            "aggregate": dict(self.aggregate),
            "per_path": records(self.per_path),
            "fills": records(self.fills),
            "holdings": records(self.holdings),
            "assumptions": {
                "execution": "previous close signal, next open",
                "liquidity": "prior completed bar volume participation cap",
                "fractional_shares": True,
                "end_of_path": "mark to market; no forced liquidation",
                "win_rate": "fraction of evaluated bars with positive portfolio return",
                "risk_free_rate": 0.0,
            },
        }


def _path_assets(ohlcv: pd.DataFrame) -> dict[Any, dict[str, pd.DataFrame]]:
    if not isinstance(ohlcv, pd.DataFrame) or ohlcv.empty:
        raise ValueError("ohlcv must be a non-empty DataFrame.")
    if ohlcv.index.has_duplicates:
        raise ValueError("OHLCV timestamps must be unique within each asset/path.")
    if not isinstance(ohlcv.index, pd.MultiIndex):
        return {0: {"asset_0": clean_ohlcv(ohlcv)}}
    if ohlcv.index.nlevels == 3:
        frame = ohlcv.copy()
        if set(frame.index.names) == {"path_id", "asset", "date"}:
            frame = frame.reorder_levels(["path_id", "asset", "date"])
        frame.index = frame.index.set_names(["path_id", "asset", "date"])
        return {
            path_id: {
                str(asset): clean_ohlcv(group.droplevel(["path_id", "asset"]))
                for asset, group in path.groupby(level="asset", sort=True)
            }
            for path_id, path in frame.groupby(level="path_id", sort=True)
        }
    if ohlcv.index.nlevels == 2 and "asset" in ohlcv.index.names:
        return {
            0: {
                str(asset): clean_ohlcv(group.droplevel("asset"))
                for asset, group in ohlcv.groupby(level="asset", sort=True)
            }
        }
    if ohlcv.index.nlevels == 2:
        return {
            path_id: {"asset_0": clean_ohlcv(group.droplevel(0))}
            for path_id, group in ohlcv.groupby(level=0, sort=True)
        }
    raise ValueError("expected date, (path_id, date), (asset, date), or (path_id, asset, date) index.")


def _asset_weights(assets: list[str], config: ExecutionConfig) -> np.ndarray:
    if config.weights is None:
        return np.full(len(assets), 1 / len(assets))
    configured = {str(key).upper(): float(value) for key, value in config.weights.items()}
    selected = np.array([configured.get(asset.upper(), 0.0) for asset in assets])
    # Accept a custom single ticker weight when the single asset is unnamed.
    if assets == ["asset_0"] and len(configured) == 1:
        selected[0] = next(iter(configured.values()))
    if selected.sum() <= 0:
        raise ValueError("weights contain no positive weight for the supplied assets.")
    return selected / selected.sum()


def _metrics(
    curve: pd.DataFrame, initial_cash: float, periods_per_year: int, *, has_initial_bar: bool
) -> dict[str, float]:
    # Keep the initial cash mark in the curve; it is not a realized return period.
    returns = curve["portfolio_return"].to_numpy(dtype=float)[int(has_initial_bar):]
    total_return = float(curve["equity"].iloc[-1] / initial_cash - 1)
    growth = 1.0 + total_return
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    annualized_volatility = volatility * np.sqrt(periods_per_year)
    annualized_log_growth = np.log(max(growth, 1e-300)) * periods_per_year / len(returns)
    annualized_return = float(np.expm1(np.clip(annualized_log_growth, -700, 700)))
    sharpe = float(np.mean(returns) / volatility * np.sqrt(periods_per_year)) if volatility > 1e-12 else 0.0
    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": float(annualized_volatility),
        "sharpe": sharpe,
        "max_drawdown": float(curve["drawdown"].min()),
        "trade_count": float(curve["fills"].sum()),
        "win_rate": float(np.mean(returns > 0)),
        "final_equity": float(curve["equity"].iloc[-1]),
        "total_fees": float(curve["fees"].sum()),
        "total_price_impact": float(curve["price_impact"].sum()),
        "total_turnover": float(curve["turnover"].sum()),
    }


def _run_path(
    path_id: Any,
    assets: dict[str, pd.DataFrame],
    strategy: StrategySpec,
    config: ExecutionConfig,
    start_at: Any,
) -> tuple[dict[str, float], pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    names = sorted(assets)
    dates = assets[names[0]].index
    for name in names[1:]:
        dates = dates.intersection(assets[name].index)
    dates = dates.sort_values()
    if len(dates) < 2:
        raise ValueError("each path needs at least two aligned observations.")
    if config.rebalance_frequency in {"weekly", "monthly"} and not isinstance(dates, pd.DatetimeIndex):
        raise ValueError("weekly/monthly rebalance requires a DatetimeIndex.")
    start = 0 if start_at is None else int(dates.searchsorted(start_at))
    if start >= len(dates):
        raise ValueError("start_at lies beyond the path.")

    aligned = {name: assets[name].loc[dates] for name in names}
    opens = np.column_stack([aligned[name]["Open"].to_numpy(dtype=float) for name in names])
    closes = np.column_stack([aligned[name]["Close"].to_numpy(dtype=float) for name in names])
    volumes = np.column_stack([aligned[name]["Volume"].to_numpy(dtype=float) for name in names])
    signals = np.column_stack([
        np.ones(len(dates)) if strategy.template == "buy_hold"
        else generate_strategy_signal(aligned[name], strategy).to_numpy(dtype=float)
        for name in names
    ])
    weights = _asset_weights(names, config)
    impacted = (config.spread_bps / 2 + config.slippage_bps) / 10000
    fee_rate = config.fee_bps / 10000
    cash = config.initial_cash
    shares = np.zeros(len(names))
    target = shares.copy()
    target_weight = shares.copy()
    target_signal_date: Any = None
    previous_equity = cash
    peak = cash
    first_allocation = False
    curve: list[dict[str, Any]] = []
    holdings: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []

    if config.rebalance_frequency == "weekly":
        periods = dates.to_period("W")
    elif config.rebalance_frequency == "monthly":
        periods = dates.to_period("M")
    else:
        periods = dates

    for i in range(start, len(dates)):
        mid = opens[i]
        open_equity = float(cash + shares @ mid)
        bar_fees = 0.0
        bar_impact = 0.0
        turnover = 0.0
        fill_count = 0
        if i > 0:
            desired_weights = signals[i - 1] * weights
            if config.rebalance_frequency == "none":
                rebalance: bool = not first_allocation and bool(np.any(desired_weights > 0))
            else:
                rebalance = i == max(start, 1) or periods[i] != periods[i - 1]
            if rebalance:
                # Quantities are sized at current opening quotes. Account for
                # estimated transaction costs when affordability is binding.
                target_weight = desired_weights.copy()
                target = open_equity * target_weight / mid
                first_allocation = True
                target_signal_date = dates[i - 1]

            # Past volume only: using today's completed volume at today's open
            # would introduce information unavailable at fill time.
            capacity = config.max_participation * volumes[i - 1]
            desired = target - shares
            sells = np.minimum(np.maximum(-desired, 0), capacity)
            sell_prices = mid * (1 - impacted)
            buys = np.minimum(np.maximum(desired, 0), capacity)
            buy_prices = mid * (1 + impacted)
            proceeds = float((sells * sell_prices * (1 - fee_rate)).sum())
            buy_cost = float((buys * buy_prices * (1 + fee_rate)).sum())
            scale = min(1.0, (cash + proceeds) / buy_cost) if buy_cost > 1e-12 else 0.0
            # All buys share scarce cash proportionally, rather than giving
            # lexicographically earlier tickers an advantage.
            buys *= max(0.0, scale)
            for side, quantities, prices in (("sell", sells, sell_prices), ("buy", buys, buy_prices)):
                direction = 1 if side == "buy" else -1
                for j, quantity in enumerate(quantities):
                    if quantity <= 1e-12:
                        continue
                    notional = float(quantity * prices[j])
                    fee = notional * fee_rate
                    impact = float(quantity * abs(prices[j] - mid[j]))
                    cash -= direction * notional + fee
                    shares[j] += direction * quantity
                    bar_fees += fee
                    bar_impact += impact
                    turnover += float(quantity * mid[j]) / max(open_equity, 1e-12)
                    fill_count += 1
                    fills.append({
                        "path_id": path_id,
                        "asset": names[j],
                        "date": dates[i],
                        "signal_date": target_signal_date,
                        "side": side,
                        "quantity": float(quantity),
                        "requested_quantity": float(abs(desired[j])),
                        "unfilled_quantity": max(0.0, float(abs(desired[j]) - quantity)),
                        "volume_capacity": float(capacity[j]),
                        "reference_price": float(mid[j]),
                        "fill_price": float(prices[j]),
                        "notional": notional,
                        "fee": fee,
                        "price_impact": impact,
                    })
            # Remove only floating-point residue, never a material overdraft.
            if cash < 0 and cash > -1e-8 * config.initial_cash:
                cash = 0.0
        equity = float(cash + shares @ closes[i])
        peak = max(peak, equity)
        bar_return = equity / previous_equity - 1
        exposure = float(shares @ closes[i] / equity)
        curve.append({
            "path_id": path_id,
            "date": dates[i],
            "equity": equity,
            "cash": cash,
            "position": exposure,
            "portfolio_return": bar_return,
            "strategy_return": bar_return,
            "drawdown": equity / peak - 1,
            "turnover": turnover,
            "fees": bar_fees,
            "price_impact": bar_impact,
            "fills": fill_count,
            "Close": float(closes[i, 0]),
        })
        for j, name in enumerate(names):
            holdings.append({
                "path_id": path_id,
                "asset": name,
                "date": dates[i],
                "quantity": float(shares[j]),
                "close": float(closes[i, j]),
                "market_value": float(shares[j] * closes[i, j]),
                "target_weight": float(target_weight[j]),
            })
        previous_equity = equity

    equity_curve = pd.DataFrame(curve).set_index(["path_id", "date"])
    metrics = _metrics(
        equity_curve, config.initial_cash, config.periods_per_year, has_initial_bar=start == 0
    )
    metrics["asset_count"] = float(len(names))
    return metrics, equity_curve, fills, holdings


def run_execution_backtest(
    ohlcv: pd.DataFrame,
    strategy: StrategySpec | None = None,
    config: ExecutionConfig | None = None,
    *,
    start_at: Any = None,
) -> ExecutionReport:
    """Run independent cash/share ledgers for each path of aligned OHLCV bars.

    At each scheduled rebalance, use the prior signal and next opening quote;
    retry volume/cash-constrained quantities until the next scheduled decision.
    With "none", enter on the first active signal, then hold the initial basket.
    `start_at` permits historical indicator warm-up without trading before the
    evaluation period. All returned paths begin with fresh initial cash.
    """
    strategy = strategy or make_strategy_spec("sma_crossover")
    config = config or ExecutionConfig()
    metrics = []
    curves = []
    fills: list[dict[str, Any]] = []
    holdings: list[dict[str, Any]] = []
    for path_id, assets in _path_assets(ohlcv).items():
        row, curve, path_fills, path_holdings = _run_path(path_id, assets, strategy, config, start_at)
        metrics.append({"path_id": path_id, **row})
        curves.append(curve)
        fills.extend(path_fills)
        holdings.extend(path_holdings)
    per_path = pd.DataFrame(metrics).set_index("path_id").sort_index()
    returns = per_path["total_return"].to_numpy()
    drawdowns = per_path["max_drawdown"].to_numpy()
    sharpes = per_path["sharpe"].to_numpy()
    profitable = float(np.mean(returns > 0))
    aggregate = {
        "median_return": float(np.median(returns)),
        "return_p05": float(np.quantile(returns, 0.05)),
        "return_p95": float(np.quantile(returns, 0.95)),
        "worst_drawdown": float(np.min(drawdowns)),
        "percent_profitable": profitable,
        "median_sharpe": float(np.median(sharpes)),
        "robustness_score": float(np.clip(profitable * (1 + np.median(sharpes)) - np.mean(
            np.maximum(-returns, 0)
        ), 0, 1)),
        "median_fees": float(per_path["total_fees"].median()),
        "median_price_impact": float(per_path["total_price_impact"].median()),
    }
    fill_columns = [
        "path_id", "asset", "date", "signal_date", "side", "quantity", "requested_quantity",
        "unfilled_quantity", "volume_capacity", "reference_price", "fill_price", "notional", "fee", "price_impact",
    ]
    return ExecutionReport(
        config=config,
        per_path=per_path,
        equity_curves=pd.concat(curves).sort_index(),
        aggregate=aggregate,
        fills=pd.DataFrame(fills, columns=fill_columns),
        holdings=pd.DataFrame(holdings).set_index(["path_id", "asset", "date"]).sort_index(),
    )
