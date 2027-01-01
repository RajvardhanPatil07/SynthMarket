from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from synthmarket.benchmark import benchmark_fidelity, run_research_benchmark
from synthmarket.evaluation.regimes import classify_volatility_regimes, transition_matrix
from synthmarket.evaluation.utility import training_utility
from synthmarket.evaluator import _average_grouped_acf, _grouped_ljung_box
from synthmarket.validation.temporal import chronological_split


def _prices() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, (260, 2)), axis=0)),
        index=pd.date_range("2020-01-01", periods=260),
        columns=["A", "B"],
    )


def test_benchmark_train_does_not_see_holdout() -> None:
    prices = _prices()
    fitted = []

    class Spy:
        def fit(self, data):
            fitted.append(data.copy())
            self.data = data

        def generate(self, n_paths, length, seed):
            rng = np.random.default_rng(seed)
            index = rng.integers(len(self.data), size=(n_paths, length))
            return self.data[index]

    result = run_research_benchmark(
        prices, ["spy", "other"], seeds=(seed for seed in (1, 2)), n_paths=3,
        horizon=20, purge_rows=2, model_factory=lambda name, seed: Spy(),
    )
    split = chronological_split(prices, min_train_rows=31, purge_rows=2)
    expected = np.diff(np.log(split.train.to_numpy()), axis=0)
    assert len(fitted) == len(result["results"]) == 4
    for value in fitted:
        np.testing.assert_array_equal(value, expected)
    assert result["split"]["sizes"]["train"] == len(split.train)
    assert result["summary"][0]["runs"] == 2
    assert "test_utility_real_plus_synthetic_mse" in result["results"][0]["metrics"]
    json.dumps(result, allow_nan=False)


def test_fidelity_identical_paths_and_cross_asset_dependence() -> None:
    rng = np.random.default_rng(17)
    one = rng.normal(0, 0.01, 40)
    real = np.column_stack([one, one])
    paths = np.repeat(real[None], 3, axis=0)
    metrics = benchmark_fidelity(real, paths, real)
    assert metrics["cross_asset_correlation_mae"] == pytest.approx(0, abs=1e-14)
    assert metrics["wasserstein"] == pytest.approx(0)
    assert metrics["return_acf_mae"] == pytest.approx(0, abs=1e-14)
    assert metrics["regime_frequency_mae"] == pytest.approx(0)
    paths[:, :, 1] *= -1
    assert benchmark_fidelity(real, paths, real)["cross_asset_correlation_mae"] == pytest.approx(2)


def test_no_path_boundary_in_acf_or_ljung_box() -> None:
    paths = pd.Series(
        [0., 1., 2., 3., 4., 100., 101., 102., 103., 104.],
        index=pd.MultiIndex.from_product([[0, 1], range(5)]),
    )
    single = pd.Series([0., 1., 2., 3., 4.])
    np.testing.assert_allclose(_average_grouped_acf(paths, 2), _average_grouped_acf(single, 2))
    assert _grouped_ljung_box(paths, 2)["statistic"] == pytest.approx(
        2 * _grouped_ljung_box(single, 2)["statistic"]
    )


def test_flat_regimes_and_gaps() -> None:
    labels = classify_volatility_regimes(pd.Series(np.zeros(80)))
    assert set(labels.dropna()) == {"low_vol"}
    report = transition_matrix(pd.Series(["low_vol", pd.NA, "high_vol"], dtype="string"))
    assert report.loc["low_vol", "high_vol"] == 0
    fixed = classify_volatility_regimes(pd.Series(np.tile([0., 0.03], 20)), thresholds=(0., 0.))
    assert set(fixed.dropna()) == {"high_vol"}


def test_split_rejects_duplicate_dates_and_supports_purge() -> None:
    prices = _prices()
    base = chronological_split(prices)
    purged = chronological_split(prices, purge_rows=3)
    assert purged.validation.index[0] == base.validation.index[3]
    assert purged.test.index[0] == base.test.index[3]
    with pytest.raises(ValueError, match="unique"):
        chronological_split(pd.concat([prices, prices.iloc[:1]]))


def test_utility_equal_budget_and_untouched_targets() -> None:
    rng = np.random.default_rng(3)
    train = rng.normal(0, 0.02, (60, 2))
    generated = np.stack([train, train], axis=0)
    test = rng.normal(0, 0.02, (30, 2))
    comparison = training_utility(train, generated, test, seed=0)
    assert {metrics["training_examples"] for metrics in comparison.values()} == {55}
    assert {metrics["test_examples"] for metrics in comparison.values()} == {25}
    assert all(0 <= metrics["directional_accuracy"] <= 1 for metrics in comparison.values())
