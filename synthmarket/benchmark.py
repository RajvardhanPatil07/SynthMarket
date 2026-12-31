"""Reproducible benchmark helpers for comparing synthetic-market generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

from .evaluation.regimes import classify_volatility_regimes, volatility_thresholds
from .evaluation.tail_risk import expected_shortfall, value_at_risk
from .evaluation.utility import training_utility
from .validation.temporal import chronological_split


@dataclass(frozen=True)
class BenchmarkResult:
    """One model's benchmark outcome."""

    model: str
    seed: int
    metrics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "seed": self.seed, "metrics": dict(self.metrics)}


def summarize_results(results: Iterable[BenchmarkResult]) -> list[dict[str, Any]]:
    """Aggregate repeated runs into mean/std metrics per model."""

    grouped: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.model, []).append(result)

    summary: list[dict[str, Any]] = []
    for model, model_results in sorted(grouped.items()):
        metric_names = sorted({name for result in model_results for name in result.metrics})
        metrics: dict[str, dict[str, float]] = {}
        for name in metric_names:
            values = [result.metrics[name] for result in model_results if name in result.metrics]
            array = np.asarray(values, dtype=float)
            array = array[np.isfinite(array)]
            if len(array):
                metrics[name] = {
                    "mean": float(array.mean()),
                    "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
                    "p05": float(np.quantile(array, 0.05)),
                    "p95": float(np.quantile(array, 0.95)),
                }
        summary.append({"model": model, "runs": len(model_results), "metrics": metrics})
    return summary


def run_benchmark(
    model_names: Iterable[str],
    evaluator: Callable[[str, int], Mapping[str, float]],
    *,
    seeds: Iterable[int] = (1, 2, 3),
) -> list[BenchmarkResult]:
    """Run the same evaluator across models and repeated seeds."""

    results: list[BenchmarkResult] = []
    seed_values = tuple(seeds)
    for model in model_names:
        for seed in seed_values:
            metrics = dict(evaluator(model, int(seed)))
            results.append(BenchmarkResult(model=model, seed=int(seed), metrics=metrics))
    return results


def _log_returns(prices: pd.DataFrame) -> np.ndarray:
    return np.diff(np.log(prices.to_numpy(dtype=float)), axis=0)


def _asset_correlation(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    norms = np.sqrt((centered**2).sum(axis=0))
    safe = np.where(norms > 0, norms, 1)
    normalized = centered / safe
    corr = normalized.T @ normalized
    np.fill_diagonal(corr, 1.0)
    return corr


def _lag_correlations(paths: np.ndarray, lag_count: int, *, squared: bool = False) -> np.ndarray:
    values = paths**2 if squared else paths
    centered = values - values.mean(axis=1, keepdims=True)
    norms = (centered**2).sum(axis=1)
    result = []
    for lag in range(1, lag_count + 1):
        products = (centered[:, :-lag] * centered[:, lag:]).sum(axis=1)
        acf = np.divide(products, norms, out=np.zeros_like(products), where=norms > 0)
        result.append(acf.mean(axis=0))
    return np.asarray(result)


def _leverage(paths: np.ndarray) -> np.ndarray:
    # lag-one return / next squared-return correlation, within each path.
    left = paths[:, :-1]
    right = paths[:, 1:] ** 2
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    denom = np.sqrt((left**2).sum(axis=1) * (right**2).sum(axis=1))
    numerator = (left * right).sum(axis=1)
    return np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > 0).mean(axis=0)


_REGIMES = ("low_vol", "medium_vol", "high_vol")


def _regime_signature(paths: np.ndarray, thresholds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(3)
    transitions = np.zeros((3, 3))
    for path in paths:
        labels = classify_volatility_regimes(pd.Series(path), thresholds=thresholds)
        codes = pd.Categorical(labels, categories=_REGIMES).codes
        for state in range(3):
            counts[state] += np.count_nonzero(codes == state)
            for nxt in range(3):
                transitions[state, nxt] += np.count_nonzero((codes[:-1] == state) & (codes[1:] == nxt))
    counts /= max(counts.sum(), 1)
    totals = transitions.sum(axis=1, keepdims=True)
    transitions = np.divide(transitions, totals, out=np.zeros_like(transitions), where=totals > 0)
    return counts, transitions


def _neighbor_diagnostics(
    train: np.ndarray, real: np.ndarray, synthetic: np.ndarray,
) -> dict[str, float]:
    """Compare nearest window distances to equal-sized train and holdout samples."""
    window = min(10, max(3, min(len(real), synthetic.shape[1]) // 2))

    def windows(paths: np.ndarray, limit: int) -> np.ndarray:
        view = np.lib.stride_tricks.sliding_window_view(paths, window_shape=window, axis=1)
        count = view.shape[0] * view.shape[1]
        indices = np.linspace(0, count - 1, min(count, limit), dtype=int)
        picked = view[indices // view.shape[1], indices % view.shape[1]]
        return picked.reshape(len(indices), -1)

    reference_count = min(len(train) - window + 1, len(real) - window + 1, 256)
    train_windows = windows(train[None], reference_count)
    holdout_windows = windows(real[None], reference_count)
    generated = windows(synthetic, 128)
    distance_train = cdist(generated, train_windows).min(axis=1) / np.sqrt(generated.shape[1])
    distance_holdout = cdist(generated, holdout_windows).min(axis=1) / np.sqrt(generated.shape[1])
    return {
        "neighbor_train_median_rms": float(np.median(distance_train)),
        "neighbor_holdout_median_rms": float(np.median(distance_holdout)),
        "neighbor_train_near_duplicate_rate": float(np.mean(distance_train < 1e-8)),
        "neighbor_holdout_near_duplicate_rate": float(np.mean(distance_holdout < 1e-8)),
        "neighbor_reference_windows": float(reference_count),
    }


def benchmark_fidelity(
    real_returns: np.ndarray,
    synthetic_returns: np.ndarray,
    training_returns: np.ndarray,
) -> dict[str, float]:
    """Compare independent generated paths with real holdout log returns.

    Lag statistics use within-path pairs only. Marginal distances and tail risk
    pool across paths by asset. Regime boundaries come from training data.
    All assets are weighted equally. Losses use log-return magnitudes.
    """
    real = np.asarray(real_returns, dtype=float)
    synthetic = np.asarray(synthetic_returns, dtype=float)
    train = np.asarray(training_returns, dtype=float)
    if (
        real.ndim != 2 or synthetic.ndim != 3 or train.ndim != 2
        or not real.shape[1] == synthetic.shape[2] == train.shape[1]
        or min(len(real), synthetic.shape[1], len(train)) < 10 or synthetic.shape[0] < 1
        or not all(np.isfinite(x).all() for x in (real, train, synthetic))
    ):
        raise ValueError("Fidelity requires finite, matched arrays and at least ten observations per path.")
    flattened = synthetic.reshape(-1, real.shape[1])
    lag = min(20, len(real) - 1, synthetic.shape[1] - 1)
    result = {
        "return_acf_mae": float(np.abs(
            _lag_correlations(real[None], lag) - _lag_correlations(synthetic, lag)
        ).mean()),
        "squared_return_acf_mae": float(np.abs(
            _lag_correlations(real[None], lag, squared=True) - _lag_correlations(synthetic, lag, squared=True)
        ).mean()),
        "leverage_mae": float(np.abs(_leverage(real[None]) - _leverage(synthetic)).mean()),
    }
    if real.shape[1] > 1:
        rows, cols = np.triu_indices(real.shape[1], k=1)
        result["cross_asset_correlation_mae"] = float(np.abs(
            _asset_correlation(real) - _asset_correlation(flattened)
        )[rows, cols].mean())
    by_asset: list[dict[str, float]] = []
    for asset in range(real.shape[1]):
        target = real[:, asset]
        generated = flattened[:, asset]
        paths = synthetic[:, :, asset]
        thresholds = volatility_thresholds(pd.Series(train[:, asset]))
        real_freq, real_transition = _regime_signature(target[None], thresholds)
        synthetic_freq, synthetic_transition = _regime_signature(paths, thresholds)
        target_var, generated_var = value_at_risk(target), value_at_risk(generated)
        target_es, generated_es = expected_shortfall(target), expected_shortfall(generated)
        path_var = np.asarray([value_at_risk(path) for path in paths])
        target_q = np.quantile(target, [0.01, 0.05, 0.5, 0.95, 0.99])
        synth_q = np.quantile(generated, [0.01, 0.05, 0.5, 0.95, 0.99])
        by_asset.append({
            "wasserstein": float(stats.wasserstein_distance(target, generated)),
            "ks_statistic": float(stats.ks_2samp(target, generated).statistic),
            "quantile_mae": float(np.abs(target_q - synth_q).mean()),
            "real_var99": target_var,
            "synthetic_var99": generated_var,
            "var99_abs_error": abs(target_var - generated_var),
            "real_es99": target_es,
            "synthetic_es99": generated_es,
            "es99_abs_error": abs(target_es - generated_es),
            "regime_frequency_mae": float(np.abs(real_freq - synthetic_freq).mean()),
            "regime_transition_mae": float(np.abs(real_transition - synthetic_transition).mean()),
            "path_var99_p05": float(np.quantile(path_var, 0.05)),
            "path_var99_p95": float(np.quantile(path_var, 0.95)),
        })
    result.update({key: float(np.mean([m[key] for m in by_asset])) for key in by_asset[0]})
    result.update(_neighbor_diagnostics(train, real, synthetic))
    return result


def _default_model_factory(name: str, seed: int, horizon: int) -> Any:
    from .models.registry import get_model

    if name == "kronos":
        raise ValueError("Kronos requires dated OHLCV and an explicitly verified pretrained checkpoint.")
    settings = {"sequence_length": horizon} if name in {"wgan-gp", "conditional-diffusion"} else {}
    return get_model(name, seed=seed, **settings)


def run_research_benchmark(
    prices: pd.DataFrame,
    model_names: Iterable[str],
    *,
    seeds: Iterable[int] = (1, 2, 3),
    n_paths: int = 16,
    horizon: int | None = None,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    purge_rows: int = 0,
    model_factory: Callable[[str, int], Any] | None = None,
) -> dict[str, Any]:
    """Fit each generator to training closes only; compare fixed held-out splits.

    Prices must contain aligned positive close prices by asset. Splits happen
    before return transforms, and no return spans a split boundary. Model and
    hyperparameter choices are predeclared; choose on validation, reserve test
    for final reporting. Models must fit chronological arrays and generate
    independent paths of log returns.
    """
    if prices.empty or prices.columns.has_duplicates or prices.shape[1] < 1:
        raise ValueError("Prices must have at least one unique asset column.")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite, strictly positive aligned closes.")
    names = tuple(model_names)
    seed_values = tuple(seeds)
    if not names or not seed_values or len(set(names)) != len(names) or len(set(seed_values)) != len(seed_values):
        raise ValueError("Specify non-empty, unique model names and seeds.")
    if n_paths < 1:
        raise ValueError("n_paths must be positive.")
    split = chronological_split(
        prices, validation_fraction=validation_fraction, test_fraction=test_fraction,
        min_train_rows=31, purge_rows=purge_rows,
    )
    train, validation, test = (_log_returns(frame) for frame in (split.train, split.validation, split.test))
    if min(len(validation), len(test)) < 10:
        raise ValueError("At least 11 close prices per holdout are required.")
    length = min(len(validation), len(test)) if horizon is None else horizon
    if not 10 <= length <= min(len(validation), len(test)):
        raise ValueError("horizon must be between 10 and the shortest holdout return length.")
    factory = model_factory or (lambda name, seed: _default_model_factory(name, seed, length))

    def evaluate(name: str, seed: int) -> dict[str, float]:
        model = factory(name, seed)
        model.fit(train.copy())
        generated = np.asarray(model.generate(n_paths, length, seed=seed), dtype=float)
        if generated.shape != (n_paths, length, prices.shape[1]) or not np.isfinite(generated).all():
            raise ValueError(f"{name} returned invalid paths; expected {(n_paths, length, prices.shape[1])}.")
        metrics = {}
        # Both evaluation samples are contiguous, equal-horizon blocks.
        for label, holdout in (("validation", validation), ("test", test)):
            metrics.update({
                f"{label}_{k}": v for k, v in benchmark_fidelity(holdout[:length], generated, train).items()
            })
        utility = training_utility(train, generated, test[:length], seed=seed)
        metrics.update({f"test_utility_{name}_{k}": v for name, report in utility.items() for k, v in report.items()})
        return metrics

    results = run_benchmark(names, evaluate, seeds=seed_values)
    return {
        "assets": [str(asset) for asset in prices.columns],
        "split": {
            "sizes": split.sizes,
            "dates": {
                name: {"start": str(frame.index[0]), "end": str(frame.index[-1])}
                for name, frame in (("train", split.train), ("validation", split.validation), ("test", split.test))
            },
            "purge_rows": purge_rows,
            "evaluated_returns_per_holdout": length,
        },
        "n_paths": n_paths,
        "horizon": length,
        "results": [result.to_dict() for result in results],
        "summary": summarize_results(results),
        "notes": [
            "Splits and return transforms are independent; training receives no holdout values.",
            "Choose models on validation; test metrics are for fixed choices, not repeated optimization.",
            "p05/p95 are empirical spreads, not confidence intervals; tail estimates need large samples.",
            "Utility is a fixed next-return ridge prediction diagnostic, not a trading performance claim.",
            "Nearest-neighbor distances use equal-sized train/holdout reference samples; not a privacy guarantee.",
        ],
    }
