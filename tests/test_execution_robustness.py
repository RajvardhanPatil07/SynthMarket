from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from synthmarket.evaluation.robustness import (
    deflated_sharpe,
    parameter_sensitivity,
    path_robustness,
    probabilistic_sharpe,
    walk_forward_test,
)
from synthmarket.execution import ExecutionConfig, run_execution_backtest
from synthmarket.strategies import make_strategy_spec


def _frame(
    close: list[float] | np.ndarray,
    opens: list[float] | np.ndarray | None = None,
    volumes: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    close_arr = np.asarray(close, dtype=float)
    open_arr = close_arr if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({
        "Open": open_arr,
        "High": np.maximum(close_arr, open_arr) * 1.01,
        "Low": np.minimum(close_arr, open_arr) * 0.99,
        "Close": close_arr,
        "Volume": np.full(len(close_arr), 100000.0) if volumes is None else volumes,
    }, index=pd.date_range("2020-01-01", periods=len(close_arr), freq="B"))


def _zero_cost(**overrides) -> ExecutionConfig:
    return ExecutionConfig(**{
        "initial_cash": 1000.0, "fee_bps": 0.0, "spread_bps": 0.0, "slippage_bps": 0.0, **overrides,
    })


def test_next_open_excludes_unowned_overnight_gap() -> None:
    frame = _frame([100, 210, 220], [100, 200, 220])
    report = run_execution_backtest(
        frame, make_strategy_spec("buy_hold"), _zero_cost(rebalance_frequency="none")
    )
    assert report.fills.iloc[0]["date"] == frame.index[1]
    assert report.fills.iloc[0]["signal_date"] == frame.index[0]
    assert report.fills.iloc[0]["fill_price"] == 200
    assert report.fills.iloc[0]["quantity"] == 5
    assert report.equity_curves["equity"].tolist() == [1000, 1050, 1100]
    assert report.per_path.loc[0, "final_equity"] == 1100
    assert json.dumps(report.to_dict(), allow_nan=False)


def test_partial_fills_lag_volume_and_charge_all_costs() -> None:
    frame = _frame([100, 100, 100], volumes=[2, 100, 100])
    config = ExecutionConfig(
        initial_cash=1000, fee_bps=100, spread_bps=120, slippage_bps=40, max_participation=0.5,
        rebalance_frequency="none",
    )
    report = run_execution_backtest(frame, make_strategy_spec("buy_hold"), config)
    first = report.fills.iloc[0]
    assert first["quantity"] == 1
    assert first["unfilled_quantity"] == 9
    assert first["fill_price"] == 101
    assert first["fee"] == pytest.approx(1.01)
    assert report.equity_curves.iloc[1]["equity"] == pytest.approx(997.99)
    assert report.equity_curves["cash"].min() >= -1e-8
    assert (report.holdings["quantity"] >= 0).all()
    assert (report.fills["quantity"] <= report.fills["volume_capacity"]).all()
    altered = frame.copy()
    altered.iloc[1, altered.columns.get_loc("Volume")] = 1
    changed = run_execution_backtest(altered, make_strategy_spec("buy_hold"), config)
    assert changed.fills.iloc[0]["quantity"] == first["quantity"]


def test_positions_drift_between_rebalances_and_ledgers_reconcile() -> None:
    first = _frame([100, 100, 200, 200])
    second = _frame([100, 100, 100, 100])
    panel = pd.concat({"A": first, "B": second}, names=["asset", "date"])
    report = run_execution_backtest(panel, make_strategy_spec("buy_hold"), _zero_cost(rebalance_frequency="none"))
    assert report.per_path.loc[0, "final_equity"] == pytest.approx(1500)
    a = report.holdings.xs("A", level="asset")
    b = report.holdings.xs("B", level="asset")
    assert a["quantity"].iloc[-1] == b["quantity"].iloc[-1] == 5
    values = report.holdings["market_value"].groupby(level=["path_id", "date"]).sum()
    np.testing.assert_allclose(report.equity_curves["equity"], report.equity_curves["cash"] + values)
    daily = run_execution_backtest(panel, make_strategy_spec("buy_hold"), _zero_cost())
    assert len(daily.fills) > len(report.fills)
    assert daily.equity_curves["cash"].min() >= -1e-8


def test_sell_is_next_open_and_no_short_inventory() -> None:
    frame = _frame([100, 100, 120, 130, 75, 70, 80])
    strategy = make_strategy_spec("sma_crossover", {"short_window": 2, "long_window": 3})
    report = run_execution_backtest(frame, strategy, _zero_cost())
    sells = report.fills.query("side == 'sell'")
    assert not sells.empty
    assert (sells["date"] > sells["signal_date"]).all()
    assert (report.holdings["quantity"] >= -1e-12).all()
    assert report.equity_curves["cash"].min() >= -1e-8


def test_zero_liquidity_and_independent_paths() -> None:
    first = _frame([100, 110, 120], volumes=[0, 0, 0])
    second = _frame([100, 100, 200])
    panel = pd.concat({0: first, 1: second}, names=["path_id", "date"])
    report = run_execution_backtest(panel, make_strategy_spec("buy_hold"), _zero_cost())
    assert report.per_path.loc[0, "final_equity"] == 1000
    assert report.per_path.loc[1, "final_equity"] == 2000
    assert set(report.fills["path_id"]) == {1}
    summary = path_robustness({"baseline": report.per_path})
    assert summary["baseline"]["path_count"] == 2
    assert summary["baseline"]["profitable_fraction"] == 0.5


def test_sharpe_diagnostics_use_period_units_and_deflate_multiple_trials() -> None:
    rng = np.random.default_rng(17)
    returns = rng.normal(0.003, 0.01, size=200)
    psr = probabilistic_sharpe(returns)
    dsr = deflated_sharpe(returns, [-0.1, 0.0, 0.1, 0.2, 0.3])
    assert psr is not None and 0 <= psr <= 1
    assert dsr["benchmark_period_sharpe"] > 0
    assert dsr["probability"] <= psr
    assert deflated_sharpe(returns, [0.1])["probability"] == psr
    assert probabilistic_sharpe([0.0] * 100) is None
    with pytest.raises(ValueError, match="finite"):
        probabilistic_sharpe([0.1, np.nan, 0.2, 0.3])


def test_walk_forward_selection_uses_only_train_and_keeps_test_folds_disjoint() -> None:
    prices = 100 * np.exp(np.cumsum(np.random.default_rng(16).normal(0.001, 0.02, 90)))
    history = _frame(prices)
    candidates = [
        make_strategy_spec("buy_hold"),
        make_strategy_spec("sma_crossover", {"short_window": 2, "long_window": 5}),
        make_strategy_spec("sma_crossover", {"short_window": 3, "long_window": 9}),
    ]
    first = walk_forward_test(history, candidates, 30, 15, _zero_cost())
    assert first["fold_count"] == 4
    assert first["out_of_sample_bars"] == 60
    for fold in first["folds"]:
        assert fold["train_end"] < fold["test_start"]
    for previous, current in zip(first["folds"], first["folds"][1:], strict=False):
        assert previous["test_end"] < current["test_start"]

    changed = history.copy()
    changed.iloc[40:, :4] *= 8.0
    second = walk_forward_test(changed, candidates, 30, 15, _zero_cost())
    assert first["folds"][0]["selected_id"] == second["folds"][0]["selected_id"]
    assert first["folds"][0]["train_metrics"] == second["folds"][0]["train_metrics"]
    assert first["folds"][0]["test_metrics"] != second["folds"][0]["test_metrics"]

    sensitivity = parameter_sensitivity(history, candidates, _zero_cost())
    assert sensitivity["trial_count"] == 3
    assert len(sensitivity["candidates"]) == 3
    assert json.dumps(first, allow_nan=False)


def test_validation_rejects_invalid_execution_config_and_paths() -> None:
    with pytest.raises(ValueError, match="max_participation"):
        ExecutionConfig(max_participation=1.1)
    with pytest.raises(ValueError, match="duplicate|unique"):
        frame = _frame([100, 120])
        run_execution_backtest(pd.concat([frame, frame]))
