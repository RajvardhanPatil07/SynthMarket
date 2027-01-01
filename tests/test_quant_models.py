"""Regression and statistical sanity checks for the CPU model registry."""

import numpy as np
import pytest

from synthmarket.models.baselines import (
    BlockBootstrapModel,
    GaussianGarchModel,
    GJRGarchModel,
    RegimeSwitchingModel,
    StationaryBootstrapModel,
    StudentTGarchModel,
)
from synthmarket.models.registry import get_model, list_models


def correlated_t_fixture(length: int = 600) -> np.ndarray:
    rng = np.random.default_rng(234)
    noise = rng.standard_normal((length, 2)) @ np.linalg.cholesky(np.array([[1, 0.85], [0.85, 1]])).T
    return 0.01 * noise * np.sqrt(3 / rng.chisquare(5, (length, 1)))


@pytest.mark.parametrize("name", ["stationary-bootstrap", "student-t-garch", "gjr-garch", "regime-switching"])
def test_cpu_model_registry_contract_and_seeded_roundtrip(name, tmp_path):
    assert name in {entry["name"] for entry in list_models()}
    model = get_model(name, seed=41)
    with pytest.raises(RuntimeError):
        model.generate(2, 10)
    model.fit(correlated_t_fixture())
    paths = model.generate(12, 50)
    assert paths.shape == (12, 50, 2)
    assert np.isfinite(paths).all()
    assert np.array_equal(paths, model.generate(12, 50))
    assert not np.array_equal(paths, model.generate(12, 50, seed=99))
    restored = type(model).load(model.save(tmp_path / name))
    assert np.array_equal(paths, restored.generate(12, 50))
    with pytest.raises(ValueError):
        model.generate(0, 50)


def test_block_bootstrap_never_crosses_supplied_window_boundary():
    windows = np.array([[[0], [1], [2], [3]], [[100], [101], [102], [103]]])
    model = BlockBootstrapModel(block_length=4, seed=10).fit(windows)
    paths = model.generate(25, 16)
    blocks = paths.reshape(-1, 4)
    assert np.all(np.diff(blocks, axis=1) == 1)


def test_gaussian_garch_fits_independent_sequences_without_artificial_transitions():
    rng = np.random.default_rng(21)
    windows = rng.normal(size=(4, 50, 2))
    windows[0] *= 0.01
    windows[1] *= 4
    original = GaussianGarchModel().fit(windows)
    reversed_windows = GaussianGarchModel().fit(windows[::-1])
    assert original.parameters is not None and reversed_windows.parameters is not None
    for first, second in zip(original.parameters, reversed_windows.parameters, strict=True):
        assert np.allclose(list(first.to_dict().values()), list(second.to_dict().values()))


def test_old_block_bootstrap_checkpoints_still_load(tmp_path):
    rows = np.arange(60, dtype=float).reshape(30, 2)
    path = tmp_path / "legacy.npz"
    np.savez_compressed(path, rows=rows, block_length=np.asarray(5))
    model = BlockBootstrapModel.load(path)
    assert model.block_length == 5
    assert np.array_equal(model.generate(3, 12, seed=9),
                          BlockBootstrapModel(block_length=5).fit(rows).generate(3, 12, seed=9))


def test_stationary_bootstrap_preserves_joint_empirical_rows_and_circular_runs():
    model = StationaryBootstrapModel(block_length=100, seed=8)
    rows = np.array([[i, -i] for i in range(20)])
    paths = model.fit(rows).generate(200, 40)
    assert np.all(paths[:, :, 0] == -paths[:, :, 1])
    assert np.mean(np.diff(paths[:, :, 0], axis=1) % 20 == 1) > 0.95


@pytest.mark.parametrize("model_type", [StudentTGarchModel, GJRGarchModel])
def test_student_garch_preserves_correlation_and_finite_stationary_variance(model_type):
    model = model_type(seed=31).fit(correlated_t_fixture(2000))
    params = model.parameters
    assert params is not None
    for param in params:
        assert param.omega >= 0
        assert param.alpha >= 0
        assert param.beta >= 0
        assert param.gamma >= 0
        assert param.persistence < 1
        assert param.df > 2
    if model_type is StudentTGarchModel:
        assert all(param.gamma == 0 for param in params)
    assert model.correlation is not None
    assert np.linalg.eigvalsh(model.correlation).min() > 0
    paths = model.generate(100, 150).reshape(-1, 2)
    assert np.isfinite(paths).all()
    assert np.corrcoef(paths.T)[0, 1] > 0.65
    standardized = (paths - paths.mean(axis=0)) / paths.std(axis=0)
    assert np.mean(standardized**4) > 3.2


def test_constant_regime_and_garch_features_are_supported():
    rows = np.full((50, 2), 0.003)
    for model in [RegimeSwitchingModel(), StudentTGarchModel(), GJRGarchModel()]:
        paths = model.fit(rows).generate(2, 12, seed=5)
        assert np.allclose(paths, rows[0])
    regime = RegimeSwitchingModel().fit(rows)
    assert np.array_equal(regime.transition_probabilities, np.array([[1.0]]))


def test_regime_transitions_do_not_cross_windows():
    windows = np.array([[[0], [0], [0]], [[10], [-10], [10]]])
    model = RegimeSwitchingModel(n_regimes=2).fit(windows)
    assert np.array_equal(model.transition_probabilities, np.eye(2))
    output = model.generate(20, 10, seed=5)
    assert np.all(np.abs(output) == np.abs(output[:, :1]))


@pytest.mark.parametrize("model_type", [BlockBootstrapModel, StudentTGarchModel, RegimeSwitchingModel])
def test_fit_rejects_empty_and_nonfinite_windows(model_type):
    with pytest.raises(ValueError):
        model_type().fit(np.empty((0, 2)))
    with pytest.raises(ValueError):
        model_type().fit(np.array([[0], [np.nan]]))
