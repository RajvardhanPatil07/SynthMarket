"""Portfolio Risk Lab unit, accounting and stress-contract tests."""

import json

import numpy as np
import pandas as pd
import pytest

from synthmarket.evaluation.portfolio_risk import _simulate, _tail_weights, portfolio_risk_report


def _prices(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    common = rng.normal(0.0002, 0.009, n)
    other = rng.normal(0.0004, 0.012, n)
    return pd.DataFrame(
        {"Alpha": 100 * np.exp(np.cumsum(common)), "Beta": 50 * np.exp(np.cumsum(0.5 * common + other))},
        index=pd.bdate_range("2020-01-02", periods=n),
    )


def test_reports_same_seed_and_strict_json() -> None:
    data = _prices()
    args = dict(weights={"Beta": 0.1, "Alpha": 0.9}, n_paths=80, horizon=15, seed=19)
    actual = portfolio_risk_report(data, **args)
    assert actual == portfolio_risk_report(data, **args)
    assert actual["weights"] == {"Alpha": 0.9, "Beta": 0.1}
    assert actual["config"]["horizon"] == 15
    assert actual["calibration"]["observations"] == len(data)
    assert actual["calibration"]["eligible_blocks"] == len(data) - 5
    assert actual["comparison"]["same_scenario_draws"] is True
    assert len(actual["portfolio"]["equity_fan"]["p50"]) == 16
    assert actual["concentration"]["effective_asset_count"] == pytest.approx(1 / 0.82)
    json.dumps(actual, allow_nan=False)


def test_weights_change_results_and_reconcile_es() -> None:
    data = _prices()
    report = portfolio_risk_report(data, weights=[0.9, 0.1], n_paths=64, seed=42)
    other = portfolio_risk_report(data, weights=[0.1, 0.9], n_paths=64, seed=42)
    assert report["portfolio"]["terminal_return"] != other["portfolio"]["terminal_return"]
    for name in ("portfolio", "buy_and_hold"):
        summary = report[name]
        rows = summary["es_components"]
        assert sum(rows["assets"].values()) + rows["transaction_cost"] == pytest.approx(
            summary["expected_shortfall"], abs=1e-11
        )
        assert summary["es_reconciliation_error"] == pytest.approx(0, abs=1e-11)
        assert summary["expected_shortfall"] >= summary["var"]
    assert report["portfolio"]["mean_turnover"] > 0
    assert report["portfolio"]["mean_cost"] > 0
    assert report["buy_and_hold"]["mean_turnover"] == 0
    assert report["buy_and_hold"]["mean_cost"] == 0
    assert sum(row["buy_and_hold_component_es"] for row in report["asset_exposures"]) == pytest.approx(
        report["buy_and_hold"]["expected_shortfall"]
    )


def test_known_rebalance_cost_and_pathwise_attribution() -> None:
    gross = np.array([[[2.0, 1.0], [1.0, 2.0]]])
    weights = np.array([0.5, 0.5])
    equity, pnl, costs, turnover = _simulate(gross, weights, 1, 0.01)
    # First bar NAV 1.5, total buys+sells 0.5, cost .005; invest .7475 each.
    assert costs == pytest.approx([0.005])
    assert turnover == pytest.approx([0.5 / 1.5])
    assert equity[0] == pytest.approx([1.0, 1.495, 2.2425])
    assert pnl[0] == pytest.approx([0.5, 0.7475])
    assert 1 + pnl.sum() - costs.sum() == pytest.approx(equity[0, -1])
    buy_hold, _, hold_costs, _ = _simulate(gross, weights, None, 0.01)
    assert buy_hold[0] == pytest.approx([1.0, 1.5, 2.0])
    assert hold_costs.tolist() == [0]


def test_terminal_bar_not_rebalanced_and_zero_cost() -> None:
    gross = np.array([[[2.0, 1.0]]])
    equity, _, costs, turnover = _simulate(gross, np.array([0.5, 0.5]), 1, 0.05)
    assert equity[0, -1] == 1.5
    assert costs[0] == turnover[0] == 0
    data = _prices()
    result = portfolio_risk_report(data, n_paths=20, cost_bps=0)
    assert result["portfolio"]["mean_cost"] == 0
    hold = portfolio_risk_report(data, n_paths=20, rebalance_frequency="none")
    assert hold["portfolio"] == hold["buy_and_hold"]


def test_weighted_empirical_tail_ties_and_fractional_path() -> None:
    losses = np.array([0.0, 0.1, 0.2, 0.2, 0.5])
    var, weights, mass = _tail_weights(losses, 0.5 + 0.04)
    assert var == pytest.approx(0.2)
    assert mass == pytest.approx(2.3)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[2] == weights[3] == pytest.approx(0.65 / 2.3)
    assert weights @ losses == pytest.approx((0.5 + 1.3 * 0.2) / 2.3)
    var, weights, mass = _tail_weights(np.array([1.0, 2.0, 3.0, 4.0]), 0.75)
    assert var == 3.0
    assert weights.tolist() == [0, 0, 0, 1]
    assert mass == 1


def test_constant_assets_have_null_correlation_and_beta() -> None:
    data = pd.DataFrame({"A": np.full(40, 100.0), "B": np.full(40, 10.0)})
    result = portfolio_risk_report(data, n_paths=32, horizon=10, crash_fraction=0.2)
    assert result["correlation"] == [[None, None], [None, None]]
    assert result["historical"]["equal_weight_proxy_beta"] is None
    assert result["historical"]["per_bar_portfolio_volatility"] == 0
    assert result["portfolio"]["expected_shortfall"] == pytest.approx(0.2)
    assert result["buy_and_hold"]["expected_shortfall"] == pytest.approx(0.2)
    assert result["portfolio"]["mean_turnover"] == pytest.approx(0, abs=1e-12)
    assert result["portfolio"]["es_components"]["assets"] == pytest.approx({"A": 0.1, "B": 0.1})
    json.dumps(result, allow_nan=False)


def test_single_asset_and_market_proxy_diagnostics() -> None:
    data = _prices()
    report = portfolio_risk_report(data, n_paths=20)
    assert np.asarray(report["covariance"]).shape == (2, 2)
    assert np.asarray(report["correlation"]).diagonal() == pytest.approx([1, 1])
    assert report["historical"]["equal_weight_proxy_beta"] == pytest.approx(1.0)
    assert report["historical"]["volatility_component_sum"] == pytest.approx(
        report["historical"]["per_bar_portfolio_volatility"]
    )
    single = portfolio_risk_report(data[["Alpha"]], n_paths=20)
    assert single["historical"]["equal_weight_proxy_beta"] == pytest.approx(1)
    assert single["weights"] == {"Alpha": 1.0}
    assert single["portfolio"]["expected_shortfall"] == pytest.approx(single["buy_and_hold"]["expected_shortfall"])


@pytest.mark.parametrize(
    "weights",
    ([90, 10], [0.6, 0.6], [0.7], [1.1, -0.1], [True, False], [float("nan"), 0],
     {"Alpha": 1}, {"Alpha": 0.5, "Extra": 0.5}, [[0.5], [0.5]]),
)
def test_invalid_weights_raise(weights: object) -> None:
    with pytest.raises(ValueError, match="[Ww]eight"):
        portfolio_risk_report(_prices(), weights=weights)


@pytest.mark.parametrize(
    "kwargs", ({"horizon": 0}, {"n_paths": 0}, {"rebalance_frequency": "hourly"}, {"seed": -1},
               {"confidence": 1.0}, {"confidence": 0.5}, {"cost_bps": 501.0}, {"crash_fraction": 1.0})
)
def test_invalid_config_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        portfolio_risk_report(_prices(), **kwargs)


def test_bad_price_input_rejected() -> None:
    data = _prices()
    for bad in (data.iloc[::-1], data.iloc[:5], data.assign(Alpha=0), data.assign(Alpha=np.nan)):
        with pytest.raises(ValueError):
            portfolio_risk_report(bad)
    duplicate = data.copy()
    duplicate.columns = ["Alpha", "Alpha"]
    with pytest.raises(ValueError, match="unique"):
        portfolio_risk_report(duplicate)
