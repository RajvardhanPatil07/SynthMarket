import json

import numpy as np
import pandas as pd
import pytest

from synthmarket.evaluation.dynamic import _correlation, _q_sequence, _variance_sequence, dynamic_scenario_report


def _prices(n: int = 360, assets: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    z = rng.standard_normal((n, assets))
    if assets > 1:
        # Changing dependence is manufactured but allows deterministic diagnostics.
        rho = np.where(np.arange(n) % 100 < 50, .92, -.45)
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    sigma = np.where(np.arange(n) % 40 < 10, .025, .008)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(z * sigma[:, None], axis=0)),
        index=pd.bdate_range("2020-01-01", periods=n),
        columns=[f"Asset{i}" for i in range(assets)],
    )


def test_variance_and_dcc_states_exclude_current_observation() -> None:
    residuals = np.array([.01, -.03, .04, -.02])
    h = _variance_sequence(residuals, .00001, .1, .8, .0001)
    changed = residuals.copy()
    changed[2] = 10
    h_changed = _variance_sequence(changed, .00001, .1, .8, .0001)
    np.testing.assert_array_equal(h[:3], h_changed[:3])
    assert h_changed[3] > h[3]
    z = np.column_stack((residuals, -residuals)) / .01
    z_changed = z.copy()
    z_changed[2] = [10, 20]
    target = np.eye(2)
    q = _q_sequence(z, target, .1, .8)
    q_changed = _q_sequence(z_changed, target, .1, .8)
    np.testing.assert_array_equal(q[:3], q_changed[:3])
    assert not np.array_equal(q[3], q_changed[3])
    correlation = _correlation(q)
    assert float(np.min(np.linalg.eigvalsh(correlation))) > 0
    np.testing.assert_allclose(np.diagonal(correlation, axis1=-2, axis2=-1), 1)


def test_dynamic_report_is_deterministic_psd_and_strict_json() -> None:
    prices = _prices()
    result = dynamic_scenario_report(prices, horizon=15, n_paths=30, seed=7)
    assert dynamic_scenario_report(prices, horizon=15, n_paths=30, seed=7) == result
    json.dumps(result, allow_nan=False)
    dcc = result["model"]["dcc"]
    assert dcc["alpha"] >= 0 and dcc["beta"] >= 0 and dcc["persistence"] < 1
    if dcc["status"] == "constant_fallback":
        assert dcc["alpha"] == dcc["beta"] == 0
    for fit in result["model"]["marginals"]:
        assert 0 <= fit["persistence"] < 1
        assert fit["omega"] > 0
    dependence = result["dependence"]
    assert dependence["diagnostics"]["minimum_correlation_eigenvalue"] > 0
    for key in ("constant_correlation", "latest_correlation", "rolling_correlation"):
        matrix = np.array(dependence[key])
        np.testing.assert_allclose(matrix, matrix.T)
        np.testing.assert_allclose(np.diag(matrix), 1)
        assert np.min(np.linalg.eigvalsh(matrix)) > 0
    cov = np.array(dependence["latest_covariance"])
    np.testing.assert_allclose(cov, cov.T)
    assert np.min(np.linalg.eigvalsh(cov)) > 0
    comparison = result["comparison"]
    assert comparison["holdout_observations"] == result["split"]["counts"]["holdout"]
    assert comparison["dcc_minus_constant"] == pytest.approx(
        comparison["dcc"]["mean_gaussian_nll"] - comparison["constant"]["mean_gaussian_nll"]
    )


def test_final_holdout_perturbation_does_not_change_fits_or_calibration_thresholds() -> None:
    prices = _prices()
    modified = prices.copy()
    n = len(prices) - 1
    first_holdout_return = int(n * 0.8)
    # Keep the origin close untouched; modify only holdout return endpoints.
    modified.iloc[first_holdout_return + 1:] *= np.exp(
        np.arange(1, n - first_holdout_return + 1)[:, None] * .012
    )
    a = dynamic_scenario_report(prices, horizon=12, n_paths=20)
    b = dynamic_scenario_report(modified, horizon=12, n_paths=20)
    assert a["model"] == b["model"]
    assert a["dependence"]["constant_correlation"] == b["dependence"]["constant_correlation"]
    assert a["scenario"]["empirical_shock"] == b["scenario"]["empirical_shock"]
    assert [level["band_multiplier"] for level in a["calibration"]["levels"]] == [
        level["band_multiplier"] for level in b["calibration"]["levels"]
    ]
    assert a["comparison"] != b["comparison"]
    # Different recent observed state can alter the forward-looking illustrative scenario.
    assert a["scenario"]["equity_fan"] != b["scenario"]["equity_fan"]


def test_empirical_shock_is_a_training_only_one_time_overlay() -> None:
    result = dynamic_scenario_report(_prices(), horizon=10, n_paths=20)
    scenario = result["scenario"]
    shock = scenario["empirical_shock"]
    assert pd.Timestamp(shock["training_date"]) <= pd.Timestamp(result["split"]["train"]["end"])
    assert shock["basket_simple_return"] == pytest.approx(np.expm1(np.mean(shock["asset_log_returns"])))
    factor = 1 + shock["basket_simple_return"]
    for key, fan in scenario["equity_fan"].items():
        stressed = scenario["stressed_equity_fan"][key]
        assert stressed[0] == fan[0] == 1
        np.testing.assert_allclose(stressed[1:], np.array(fan[1:]) * factor)
    assert len(scenario["equity_fan"]["p50"]) == 11


def test_calibration_does_not_extrapolate_small_sample_order_statistics() -> None:
    result = dynamic_scenario_report(_prices(160, 1), horizon=20, n_paths=10)
    calibration = result["calibration"]
    assert calibration["calibration_windows"] == result["split"]["counts"]["calibration"] - 20 + 1
    assert calibration["holdout_windows"] == result["split"]["counts"]["holdout"] - 20 + 1
    assert calibration["nonoverlapping_calibration_windows"] == 1
    assert "overlap" in calibration["caveat"]
    assert result["model"]["dcc"]["status"] == "not_applicable_single_asset"
    assert result["comparison"]["dcc_minus_constant"] == pytest.approx(0)
    assert all(point["average_correlation"] is None for point in result["dependence"]["series"])
    for level in calibration["levels"]:
        if level["status"] == "available":
            assert 0 <= level["holdout_coverage"] <= 1
            assert level["holdout_coverage"] == level["holdout_covered"] / level["holdout_windows"]
            assert level["latest_lower"] <= level["latest_upper"]
        else:
            assert level["order_statistic_rank"] > calibration["calibration_windows"]
            assert level["band_multiplier"] is level["holdout_coverage"] is level["latest_lower"] is None
    assert calibration["levels"][-1]["status"] == "insufficient_calibration_windows"


def test_flat_and_identical_assets_remain_positive_definite() -> None:
    prices = _prices(180, 1)
    prices["duplicate_values"] = prices.iloc[:, 0]
    prices["flat"] = 100
    report = dynamic_scenario_report(prices, horizon=10, n_paths=10)
    assert report["model"]["marginals"][-1]["status"] == "constant_variance"
    assert report["dependence"]["diagnostics"]["minimum_correlation_eigenvalue"] > 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("settings", [{"horizon": 0}, {"horizon": 100}, {"n_paths": 3}, {"seed": -1}])
def test_bounded_hosted_inputs(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        dynamic_scenario_report(_prices(160, 1), **settings)


def test_rejects_nonpositive_and_unordered_prices() -> None:
    frame = _prices()
    invalid = frame.copy()
    invalid.iloc[20, 0] = 0
    with pytest.raises(ValueError, match="positive"):
        dynamic_scenario_report(invalid)
    with pytest.raises(ValueError, match="increasing"):
        dynamic_scenario_report(frame.iloc[::-1])


def test_failed_optimizer_reports_constant_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy.optimize import OptimizeResult

    def failed_optimizer(*args: object, **kwargs: object) -> OptimizeResult:
        return OptimizeResult(success=False, x=np.array([.1, .8]), fun=0)

    monkeypatch.setattr("synthmarket.evaluation.dynamic.minimize", failed_optimizer)
    result = dynamic_scenario_report(_prices(160), horizon=15, n_paths=10)
    assert result["model"]["dcc"]["status"] == "constant_fallback"
    assert not result["model"]["dcc"]["optimizer_success"]
    assert all(marginal["status"] == "constant_fallback" for marginal in result["model"]["marginals"])
    assert result["comparison"]["dcc_minus_constant"] == pytest.approx(0)
    json.dumps(result, allow_nan=False)


def test_seed_changes_only_simulation_and_reports_latest_conditioning() -> None:
    frame = _prices(200)
    a = dynamic_scenario_report(frame, seed=1, horizon=10, n_paths=10)
    b = dynamic_scenario_report(frame, seed=2, horizon=10, n_paths=10)
    assert a["calibration"] == b["calibration"]
    assert a["model"] == b["model"]
    assert a["comparison"] == b["comparison"]
    assert a["scenario"]["equity_fan"] != b["scenario"]["equity_fan"]
    assert a["dependence"]["series"][-1]["period"] == "next"
    assert a["dependence"]["series"][-1]["as_of"] == str(frame.index[-1])
