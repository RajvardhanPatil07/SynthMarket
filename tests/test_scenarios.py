"""Deterministic tests for hypothetical scenario controls and reverse search."""

import json
from dataclasses import replace

import numpy as np
import pytest

from synthmarket.scenarios import ScenarioConfig, generate_scenarios, reverse_stress_test


def _config(**kwargs: object) -> ScenarioConfig:
    defaults = {
        "horizon": 20,
        "n_paths": 100,
        "crash_fraction": 0.0,
        "volatility_multiplier": 1.0,
        "crisis_correlation": 0.0,
        "liquidity_fraction": 1.0,
        "liquidation_bps": 0.0,
    }
    defaults.update(kwargs)
    return ScenarioConfig(**defaults)


def test_scenario_is_deterministic_and_json_safe() -> None:
    returns = np.random.default_rng(21).normal(0, 0.01, size=(200, 3))
    config = _config()
    first = generate_scenarios(returns, config, [1, 2, 1])
    second = generate_scenarios(returns, config, [1, 2, 1])
    np.testing.assert_array_equal(first.log_returns, second.log_returns)
    np.testing.assert_array_equal(first.portfolio_equity, second.portfolio_equity)
    assert first.log_returns.shape == (100, 20, 3)
    assert first.portfolio_equity.shape == (100, 21)
    np.testing.assert_array_equal(first.weights, [0.25, 0.5, 0.25])
    np.testing.assert_array_equal(first.portfolio_equity[:, 0], 1.0)
    report = first.to_dict()
    assert len(report["equity_fan"]["p50"]) == 21
    assert report["asset_terminal_return"]["p50"] is not None
    json.dumps(report, allow_nan=False)


def test_neutral_bootstrap_preserves_contiguity() -> None:
    returns = (np.arange(40, dtype=float) / 1000.0)[:, None]
    report = generate_scenarios(returns, _config(block_length=5, horizon=20))
    chunks = report.log_returns.reshape(100, 4, 5)
    np.testing.assert_allclose(np.diff(chunks, axis=-1), 0.001, atol=1e-14)


def test_crash_factor_exact_relative_to_same_draws() -> None:
    returns = np.random.default_rng(9).normal(0, 0.02, size=(50, 2))
    config = _config()
    base = generate_scenarios(returns, config)
    shock = generate_scenarios(returns, replace(config, crash_fraction=0.3))
    np.testing.assert_allclose(shock.log_returns - base.log_returns, np.log(0.7) / 20)
    np.testing.assert_allclose(shock.portfolio_equity[:, -1], base.portfolio_equity[:, -1] * 0.7)
    assert np.all(shock.max_drawdowns >= base.max_drawdowns - 1e-12)


def test_volatility_and_crisis_correlation_controls() -> None:
    returns = np.random.default_rng(5).normal(0, 0.02, size=(300, 2))
    config = _config()
    base = generate_scenarios(returns, config).log_returns
    scaled = generate_scenarios(returns, replace(config, volatility_multiplier=2.0)).log_returns
    np.testing.assert_allclose(scaled.std(axis=(0, 1)), 2.0 * base.std(axis=(0, 1)))
    crisis = generate_scenarios(returns, replace(config, crisis_correlation=1.0)).log_returns
    assert np.corrcoef(crisis.reshape(-1, 2).T)[0, 1] == pytest.approx(1.0)
    assert abs(np.corrcoef(base.reshape(-1, 2).T)[0, 1]) < 0.2


def test_regime_conditioning_selects_more_volatile_blocks() -> None:
    returns = np.concatenate([np.tile([0.001, -0.001], 50), np.tile([0.04, -0.04], 50)])
    base = _config(block_length=4)
    calm = generate_scenarios(returns, replace(base, regime="low_vol"))
    crisis = generate_scenarios(returns, replace(base, regime="high_vol"))
    assert crisis.log_returns.std() > 20 * calm.log_returns.std()
    assert calm.eligible_blocks < len(returns)
    assert crisis.eligible_blocks < len(returns)


def test_liquidity_is_terminal_exit_cost() -> None:
    returns = np.zeros(100)
    config = _config(liquidation_bps=100)
    normal = generate_scenarios(returns, config)
    illiquid = generate_scenarios(returns, replace(config, liquidity_fraction=0.25))
    np.testing.assert_array_equal(illiquid.portfolio_equity[:, :-1], normal.portfolio_equity[:, :-1])
    np.testing.assert_allclose(normal.portfolio_equity[:, -1], 0.99)
    np.testing.assert_allclose(illiquid.portfolio_equity[:, -1], 0.96)
    np.testing.assert_allclose(illiquid.max_drawdowns, 0.04)


def test_reverse_search_smallest_grid_shock_and_unreachable_target() -> None:
    config = _config()
    result = reverse_stress_test(np.zeros(40), config, target_drawdown=0.2, grid_points=7)
    assert result["status"] == "breached"
    assert result["minimum_crash_fraction"] == pytest.approx(0.2)
    assert result["evaluated"][1]["breach_fraction"] == 0
    assert result["evaluated"][2]["breach_fraction"] == 1
    json.dumps(result, allow_nan=False)
    result = reverse_stress_test(np.zeros(40), config, target_drawdown=0.8, max_crash_fraction=0.6)
    assert result["status"] == "not_breached"
    assert result["minimum_crash_fraction"] is None


def test_reverse_search_can_breach_without_additional_shock() -> None:
    result = reverse_stress_test(np.full(40, -0.02), _config(), target_drawdown=0.2)
    assert result["minimum_crash_fraction"] == 0


def test_reverse_search_matches_direct_scenario() -> None:
    returns = np.random.default_rng(77).normal(0, 0.02, size=(70, 2))
    config = _config(crisis_correlation=0.3, liquidity_fraction=0.5, liquidation_bps=20)
    report = reverse_stress_test(returns, config, target_drawdown=0.3, weights=[1, 2], grid_points=7)
    for row in report["evaluated"]:
        direct = generate_scenarios(returns, replace(config, crash_fraction=row["crash_fraction"]), [1, 2])
        assert row["breach_fraction"] == pytest.approx(np.mean(direct.max_drawdowns >= 0.3))
        assert row["median_maximum_drawdown"] == pytest.approx(np.median(direct.max_drawdowns))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_paths": 0},
        {"horizon": 4.5},
        {"crash_fraction": 1.0},
        {"volatility_multiplier": float("nan")},
        {"liquidity_fraction": 0.0},
        {"crisis_correlation": 1.1},
        {"regime": "invented"},
        {"liquidation_bps": 500, "liquidity_fraction": 0.05},
    ],
)
def test_invalid_config(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        _config(**kwargs)


def test_invalid_arrays_and_limits() -> None:
    with pytest.raises(ValueError, match="finite"):
        generate_scenarios(np.array([np.nan] * 10), _config())
    with pytest.raises(ValueError, match="weight"):
        generate_scenarios(np.zeros((10, 2)), _config(), [1])
    with pytest.raises(ValueError, match="complete block"):
        generate_scenarios(np.zeros(3), _config())
    with pytest.raises(ValueError, match="too large"):
        generate_scenarios(np.zeros((40, 3)), _config(n_paths=5000, horizon=1000))
    with pytest.raises(ValueError, match="volatility regime"):
        generate_scenarios(np.zeros(40), _config(regime="medium_vol"))
    with pytest.raises(ValueError, match="positive"):
        reverse_stress_test(np.zeros(40), _config(), breach_probability=0.0)
