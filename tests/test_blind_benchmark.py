"""Blind benchmark regression, chronology and evidence contracts."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from synthmarket.evaluation.blind import run_blind_benchmark


def _prices(n: int = 160, assets: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    returns = rng.normal(0.0002, 0.013, size=(n, assets))
    values = 100 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(values, index=pd.bdate_range("2020-01-01", periods=n),
                        columns=[f"asset_{i}" for i in range(assets)])


class SpyModel:
    """Record exactly which data are available during training."""

    def __init__(self, name: str, fits: list[tuple[str, np.ndarray]], *, fail_at: int | None = None) -> None:
        self.name = name
        self.fits = fits
        self.fail_at = fail_at
        self.train: np.ndarray | None = None

    def fit(self, train: np.ndarray) -> SpyModel:
        self.fits.append((self.name, train.copy()))
        if self.fail_at is not None and self.train is None and len(train) >= self.fail_at:
            raise ValueError("intentional fit failure")
        self.train = train
        return self

    def generate(self, n_paths: int, length: int, *, seed: int) -> np.ndarray:
        if self.train is None:
            raise RuntimeError("Training not performed.")
        rng = np.random.default_rng(seed)
        sampled = self.train[rng.integers(0, len(self.train), size=(n_paths, length))]
        return sampled if self.name == "sample" else sampled * 5


def _run(prices: pd.DataFrame, fits: list[tuple[str, np.ndarray]], **kwargs: Any) -> dict[str, Any]:
    return run_blind_benchmark(
        prices, ["sample", "wide"], n_paths=3, seed_count=2,
        model_factory=lambda name, seed: SpyModel(name, fits), **kwargs,
    )


def test_final_perturbation_cannot_change_selection_or_development_manifest() -> None:
    original = _prices(assets=2)
    changed = original.copy()
    changed.iloc[128:, :] *= np.exp(np.arange(32)[:, None] * 0.04)
    first_fits: list[tuple[str, np.ndarray]] = []
    second_fits: list[tuple[str, np.ndarray]] = []

    first = _run(original, first_fits)
    second = _run(changed, second_fits)

    assert first["selected"] == second["selected"] == "sample"
    assert first["ranking"] == second["ranking"]
    assert first["protocol"]["selection_manifest_sha256"] == second["protocol"]["selection_manifest_sha256"]
    assert first["final"]["holdout_fingerprint"] != second["final"]["holdout_fingerprint"]
    assert first["final"]["metrics"]["ks_statistic"] != second["final"]["metrics"]["ks_statistic"]
    assert len(first_fits) == len(second_fits) == (3 * 2 * 2) + 2
    for (first_name, first_train), (second_name, second_train) in zip(first_fits, second_fits, strict=True):
        assert first_name == second_name
        np.testing.assert_array_equal(first_train, second_train)
    assert {name for name, _ in first_fits[-2:]} == {first["selected"]}
    assert {run["model"] for run in first["final"]["runs"]} == {first["selected"]}
    json.dumps(first, allow_nan=False)


def test_rolling_folds_cover_full_blocks_and_obey_one_row_embargo() -> None:
    prices = _prices()
    fits: list[tuple[str, np.ndarray]] = []
    result = _run(prices, fits, horizon=18)
    development, holdout = prices.iloc[:128], prices.iloc[128:]
    assert result["horizon"] == 18
    last_end = None
    for fold in result["folds"]:
        tr = fold["train"]
        val = fold["validation"]
        train_end = prices.index.get_loc(pd.Timestamp(tr["end"]))
        val_start = prices.index.get_loc(pd.Timestamp(val["start"]))
        val_end = prices.index.get_loc(pd.Timestamp(val["end"]))
        assert val_start - train_end == 2
        assert tr["returns"] == tr["prices"] - 1
        assert val["returns"] == val["prices"] - 1
        assert fold["matched_validation_windows"] >= 1
        assert fold["tail_evidence"]["status"] == "sparse_descriptive"
        if last_end is not None:
            assert val_start == last_end + 1
        last_end = val_end
        expected = np.diff(np.log(prices.iloc[:val_start - 1].to_numpy()), axis=0)
        for _, train in fits[(fold["fold"] - 1) * 4:fold["fold"] * 4]:
            np.testing.assert_array_equal(train, expected)

    assert last_end == len(development) - 1
    final = result["final"]
    assert final["holdout"]["start"] == str(holdout.index[0])
    assert final["holdout"]["end"] == str(holdout.index[-1])
    assert final["holdout"]["returns"] == len(holdout) - 1
    assert final["tail_evidence"]["expected_1pct_tail_observations_per_asset"] == pytest.approx(0.31)
    assert final["train"]["end"] == str(development.index[-2])
    assert final["utility"]["real_only_test_examples"]["mean"] == len(holdout) - 1 - 5
    assert result["protocol"]["embargo_rows"] == 1


def test_requested_horizon_is_clamped_and_documented() -> None:
    result = run_blind_benchmark(_prices(), ["block-bootstrap"], n_paths=2, horizon=50, seed_count=2)
    assert result["horizon"] == 20
    assert result["protocol"]["requested_horizon"] == 50
    assert result["protocol"]["effective_horizon"] == 20
    assert any("reduced to 20" in note for note in result["notes"])
    assert result["ranking"][0]["validation_score"] >= 0
    assert result["final"]["model"] == "block-bootstrap"
    json.dumps(result, allow_nan=False)


def test_failed_candidate_cannot_win_partial_results() -> None:
    fits: list[tuple[str, np.ndarray]] = []
    result = run_blind_benchmark(
        _prices(), ["sample", "wide"], n_paths=2, seed_count=2,
        model_factory=lambda name, seed: SpyModel(name, fits, fail_at=80 if name == "wide" else None),
    )
    eligible, failed = result["ranking"]
    assert eligible["model"] == "sample"
    assert eligible["successful_runs"] == eligible["attempted_runs"] == 6
    assert failed["status"] == "failed"
    assert failed["validation_score"] is None
    assert 0 < failed["successful_runs"] < failed["attempted_runs"]
    assert result["final"]["model"] == "sample"


def test_failed_final_winner_is_not_replaced_and_all_failed_skip_final() -> None:
    fits: list[tuple[str, np.ndarray]] = []
    result = run_blind_benchmark(
        _prices(), ["sample", "wide"], n_paths=2, seed_count=2,
        model_factory=lambda name, seed: SpyModel(name, fits, fail_at=120),
    )
    assert result["selected"] == "sample"
    assert result["final"]["status"] == "failed"
    assert {run["model"] for run in result["final"]["runs"]} == {"sample"}
    assert {name for name, _ in fits[-2:]} == {"sample"}

    result = run_blind_benchmark(
        _prices(), ["sample", "wide"], n_paths=2, seed_count=2,
        model_factory=lambda name, seed: SpyModel(name, [], fail_at=1),
    )
    assert result["selected"] is None
    assert result["final"]["status"] == "not_run"


@pytest.mark.parametrize("kwargs", [
    {"n_paths": True}, {"seed_count": 1}, {"folds": 8}, {"embargo_rows": 100}, {"horizon": 9},
])
def test_invalid_controls(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        run_blind_benchmark(_prices(), ["block-bootstrap"], **kwargs)


def test_invalid_temporal_index_is_rejected_not_silently_sorted() -> None:
    chronological = _prices()
    with pytest.raises(ValueError, match="ordered"):
        run_blind_benchmark(chronological.iloc[::-1], ["block-bootstrap"])
    duplicates = pd.concat([chronological.iloc[:159], chronological.iloc[158:159]])
    with pytest.raises(ValueError, match="unique"):
        run_blind_benchmark(duplicates, ["block-bootstrap"])


def test_explicit_selection_only_and_manifest_guard() -> None:
    prices = _prices()
    prices.iloc[128:] = float("nan")
    fits: list[tuple[str, np.ndarray]] = []
    selection = _run(prices, fits, evaluate_final=False)
    assert selection["selected"] == "sample"
    assert selection["final"]["status"] == "not_run"
    assert len(fits) == 12  # no final fit, even though terminal values are invalid
    fingerprint = selection["protocol"]["selection_manifest_sha256"]
    complete = _run(
        _prices(), [], expected_selection_manifest_sha256=fingerprint,
        expected_selected=selection["selected"],
    )
    assert complete["final"]["status"] == "ok"
    with pytest.raises(ValueError, match="manifest changed"):
        _run(_prices(), [], expected_selection_manifest_sha256=fingerprint, horizon=10)
    with pytest.raises(ValueError, match="winner changed"):
        _run(_prices(), [], expected_selection_manifest_sha256=fingerprint, expected_selected="wide")


def test_later_terminal_observations_are_not_discarded_at_requested_horizon() -> None:
    prices = _prices()
    adjusted = prices.copy()
    adjusted.iloc[-6:] *= np.exp(np.arange(1, 7)[:, None] * -0.08)
    first = run_blind_benchmark(prices, ["block-bootstrap"], n_paths=2, seed_count=2, horizon=10)
    second = run_blind_benchmark(adjusted, ["block-bootstrap"], n_paths=2, seed_count=2, horizon=10)
    assert first["final"]["holdout"]["returns"] == second["final"]["holdout"]["returns"] == 31
    assert first["protocol"] == second["protocol"]
    assert first["final"]["metrics"]["real_es99"] != second["final"]["metrics"]["real_es99"]
