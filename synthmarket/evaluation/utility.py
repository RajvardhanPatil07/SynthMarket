"""Synthetic-to-real utility diagnostics for trading research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class UtilityComparison:
    """Compact comparison of a strategy trained on synthetic versus real data."""

    synthetic_metric: float
    real_metric: float

    @property
    def absolute_gap(self) -> float:
        return float(self.synthetic_metric - self.real_metric)

    @property
    def relative_gap(self) -> float:
        denominator = max(abs(self.real_metric), 1e-12)
        return float(self.absolute_gap / denominator)

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "absolute_gap": self.absolute_gap, "relative_gap": self.relative_gap}


def compare_metric(synthetic_values: Iterable[float], real_values: Iterable[float]) -> UtilityComparison:
    """Compare average strategy outcomes on synthetic and real out-of-sample data."""

    synthetic = np.asarray(list(synthetic_values), dtype=float)
    real = np.asarray(list(real_values), dtype=float)
    synthetic = synthetic[np.isfinite(synthetic)]
    real = real[np.isfinite(real)]
    if len(synthetic) == 0 or len(real) == 0:
        raise ValueError("Both synthetic and real metric collections must contain finite values.")
    return UtilityComparison(float(np.mean(synthetic)), float(np.mean(real)))


def _lagged_examples(paths: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """One-step prediction pairs, without creating cross-path features."""
    values = np.asarray(paths, dtype=float)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1] <= lag or lag < 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite (paths, steps, features) returns and 0 < lag < steps.")
    features = np.concatenate([values[:, i:values.shape[1] - lag + i] for i in range(lag)], axis=-1)
    return features.reshape(-1, features.shape[-1]), values[:, lag:].reshape(-1, values.shape[-1])


def training_utility(
    real_train: np.ndarray,
    synthetic_train: np.ndarray,
    real_test: np.ndarray,
    *,
    lag: int = 5,
    seed: int = 0,
    ridge: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Evaluate equal-budget real-only, synthetic-only and mixed ridge learners.

    The target is next-step log returns. Each learner's standardization and
    coefficients use its own training examples only. All three predictions are
    evaluated on the identical real holdout; no selection on holdout outcomes.
    Directional accuracy is a prediction metric, not a claim of profitability.
    """
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and positive.")
    real_x, real_y = _lagged_examples(real_train, lag)
    synth_x, synth_y = _lagged_examples(synthetic_train, lag)
    test_x, test_y = _lagged_examples(real_test, lag)
    if not real_x.shape[1] == synth_x.shape[1] == test_x.shape[1]:
        raise ValueError("All training and test assets must match.")
    count = min(len(real_x), len(synth_x))
    if count < 2:
        raise ValueError("At least two matched training examples are needed.")
    rng = np.random.default_rng(seed)
    ri = rng.choice(len(real_x), count, replace=False)
    si = rng.choice(len(synth_x), count, replace=False)
    half = count // 2
    datasets = {
        "real_only": (real_x[ri], real_y[ri]),
        "synthetic_only": (synth_x[si], synth_y[si]),
        "real_plus_synthetic": (
            np.concatenate([real_x[ri[:half]], synth_x[si[half:]]]),
            np.concatenate([real_y[ri[:half]], synth_y[si[half:]]]),
        ),
    }
    output: dict[str, dict[str, float]] = {}
    for name, (x, y) in datasets.items():
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        x_normalized = (x - center) / scale
        target_center = y.mean(axis=0)
        coefficients = np.linalg.solve(
            x_normalized.T @ x_normalized + ridge * np.eye(x_normalized.shape[1]),
            x_normalized.T @ (y - target_center),
        )
        prediction = ((test_x - center) / scale) @ coefficients + target_center
        output[name] = {
            "mse": float(np.mean((prediction - test_y) ** 2)),
            "directional_accuracy": float(np.mean(np.sign(prediction) == np.sign(test_y))),
            "training_examples": float(count),
            "test_examples": float(len(test_y)),
        }
    return output
