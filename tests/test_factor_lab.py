"""Factor Lab contract, portfolio mechanics and leakage regression tests."""

import json

import numpy as np
import pandas as pd
import pytest

from synthmarket.evaluation.factors import CANDIDATES, _segment, benjamini_hochberg, factor_lab
from synthmarket.evaluation.utility import training_utility


def _prices(n: int = 420, assets: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(314)
    returns = rng.normal(0.0003, 0.01, (n, assets))
    returns[1:, :] += 0.1 * returns[:-1, :]
    return pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        index=pd.date_range("2022-01-01", periods=n),
        columns=[f"Asset {i}" for i in range(assets)],
    )


@pytest.mark.parametrize("assets", [1, 2, 3])
def test_factor_lab_json_and_determinism(assets: int) -> None:
    prices = _prices(assets=assets)
    result = factor_lab(prices)
    assert result == factor_lab(prices)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "ok"
    assert len(result["candidates"]) == len(CANDIDATES) == 8
    assert result["final_test"]["candidate_id"] == result["selected_candidate"]
    assert result["selected_candidate"] == max(
        result["candidates"], key=lambda row: row["validation"]["mean_net_return"]
    )["id"]
    assert all("test" not in row for row in result["candidates"])
    assert result["pbo"]["status"] == "exploratory"
    assert 0 <= result["pbo"]["value"] <= 1
    if assets == 1:
        assert "single-asset" in result["ic_kind"]
        assert "not cross-sectional IC" in result["ic_kind"]
    else:
        assert "cross-sectional" in result["ic_kind"]


def test_test_partition_does_not_influence_selection() -> None:
    prices = _prices()
    original = factor_lab(prices)
    changed = prices.copy()
    boundary = int(len(prices) * 0.8)
    changed.iloc[boundary:] *= np.exp(np.arange(len(prices) - boundary)[:, None] * 0.02)
    updated = factor_lab(changed)
    assert original["selected_candidate"] == updated["selected_candidate"]
    assert original["candidates"] == updated["candidates"]
    assert original["pbo"] == updated["pbo"]
    assert original["final_test"]["metrics"] != updated["final_test"]["metrics"]


def test_split_labels_do_not_cross_boundaries_and_target_periods_are_nonoverlapping() -> None:
    result = factor_lab(_prices(), horizon=7)
    splits = result["split"]
    for name in ("train", "validation", "test"):
        segment = splits[name]
        assert segment["start"] <= segment["first_decision"] < segment["first_entry"]
        assert segment["last_exit"] <= segment["end"]
        elapsed = pd.Timestamp(segment["last_exit"]) - pd.Timestamp(segment["first_entry"])
        assert elapsed.days == 7 * segment["n_periods"]
    assert splits["train"]["last_exit"] < splits["validation"]["first_decision"]
    assert splits["validation"]["last_exit"] < splits["test"]["first_decision"]


def test_segment_executes_one_close_later_and_pays_only_traded_notional() -> None:
    # For a positive single-asset momentum score there is exactly one entry
    # fee. An extreme jump between the signal and execution close is excluded.
    values = np.exp(np.arange(50, dtype=float) * 0.01)
    values[21:] *= 1.9
    candidate = CANDIDATES[0]
    metrics, net = _segment(np.log(values[:, None]), 20, 32, candidate, 5, 10)
    gross = np.exp(0.05)
    assert net.size == 2
    assert net[0] == pytest.approx(0.999 * gross - 1.0)
    assert net[1] == pytest.approx(gross - 1.0)
    assert metrics["mean_turnover"] == pytest.approx(0.5)
    assert metrics["net_total_return"] == pytest.approx(0.999 * gross**2 - 1.0)


def test_multiasset_cost_and_drift_reconciliation() -> None:
    # Top half of three assets selects two. Their unequal returns cause the
    # next rebalance to trade even if the chosen assets don't change.
    slopes = np.array([0.02, 0.01, 0.001])
    values = np.arange(50, dtype=float)[:, None] * slopes[None]
    metrics, net = _segment(values, 20, 32, CANDIDATES[0], 5, 10)
    relatives = np.exp(5 * slopes[:2])
    gross = relatives.mean()
    weights_before_second = 0.5 * relatives / gross
    turnover_second = np.abs(0.5 - weights_before_second).sum()
    assert net[0] == pytest.approx(gross * (1 - 0.001) - 1)
    assert net[1] == pytest.approx(gross * (1 - turnover_second * 0.001) - 1)
    assert metrics["mean_turnover"] == pytest.approx((1 + turnover_second) / 2)


def test_bh_accounts_for_untestable_hypotheses() -> None:
    q = benjamini_hochberg([0.01, 0.04, 0.03, None])
    assert q[:3] == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3])
    assert q[3] is None
    assert benjamini_hochberg([]) == []
    with pytest.raises(ValueError):
        benjamini_hochberg([float("nan")])


def test_small_samples_decline_inference() -> None:
    result = factor_lab(_prices(160), horizon=10)
    assert result["pbo"]["status"] == "insufficient_data"
    assert result["pbo"]["value"] is None
    assert all(row["validation_q_value"] is None for row in result["candidates"])


def test_constant_prices_yield_json_null_ic_and_no_inference() -> None:
    prices = _prices()
    prices.iloc[:, :] = 100.0
    result = factor_lab(prices, fee_bps=0)
    assert result["pbo"]["status"] == "indistinguishable_candidates"
    assert result["final_test"]["metrics"]["information_coefficient"] is None
    assert result["final_test"]["metrics"]["net_total_return"] == pytest.approx(0)
    assert all(row["validation_q_value"] is None for row in result["candidates"])
    json.dumps(result, allow_nan=False)


def test_augmentation_uses_only_training_returns_and_equal_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    prices = _prices()
    expected = np.diff(np.log(prices.iloc[: int(0.6 * len(prices))].to_numpy()), axis=0)
    found = False

    def observed(train: np.ndarray, simulated: np.ndarray, test: np.ndarray, **kwargs: object) -> dict:
        nonlocal found
        found = True
        np.testing.assert_allclose(train, expected)
        assert test.shape[0] == len(prices) - int(len(prices) * 0.8) - 1
        return training_utility(train, simulated, test, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("synthmarket.evaluation.factors.training_utility", observed)
    result = factor_lab(prices)
    assert found
    out = result["augmentation_utility"]["metrics"]
    assert len({row["training_examples"] for row in out.values()}) == 1
    assert len({row["test_examples"] for row in out.values()}) == 1


@pytest.mark.parametrize(
    "kwargs",
    [{"horizon": 0}, {"horizon": 11}, {"horizon": 5.0}, {"seed": -1}, {"seed": True},
     {"fee_bps": float("nan")}, {"fee_bps": -1}, {"fee_bps": 501}],
)
def test_invalid_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        factor_lab(_prices(), **kwargs)


@pytest.mark.parametrize("bad", ["duplicate", "unsorted", "nonfinite", "negative", "too_short"])
def test_reject_invalid_data(bad: str) -> None:
    prices = _prices()
    if bad == "duplicate":
        prices.index = pd.DatetimeIndex([prices.index[0]] * len(prices))
    elif bad == "unsorted":
        prices = prices.iloc[::-1]
    elif bad == "nonfinite":
        prices.iloc[0, 0] = np.nan
    elif bad == "negative":
        prices.iloc[0, 0] = -1
    else:
        prices = prices.iloc[:159]
    with pytest.raises(ValueError):
        factor_lab(prices)
