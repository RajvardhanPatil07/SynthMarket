"""Predeclared rolling model selection followed by one separate final holdout.

This is a research protocol, not an assurance against repeatedly inspecting the
same holdout. Persist the selection manifest and pre-register new configurations
before collecting a new terminal block when making publishable claims.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from ..benchmark import (
    _lag_correlations,
    _leverage,
    _regime_signature,
    benchmark_fidelity,
)
from ..data.versioning import dataframe_fingerprint
from ..models.registry import get_model
from .regimes import volatility_thresholds
from .utility import training_utility

_PROTOCOL_VERSION = "rolling-blind-v1"
# Fixed before evaluating any model. Normalize correlation differences to [0, 1].
# Tail metrics are descriptive rather than a selection objective: the expected
# number of realized 1% tail observations is typically tiny in short folds.
_SCORE_WEIGHTS = {
    "ks_statistic": 0.4,
    "return_acf_mae": 0.1,
    "squared_return_acf_mae": 0.2,
    "leverage_mae": 0.1,
    "regime_frequency_mae": 0.1,
    "cross_asset_correlation_mae": 0.1,
}
_CORRELATION_METRICS = {
    "return_acf_mae", "squared_return_acf_mae", "leverage_mae", "cross_asset_correlation_mae",
}
_MAX_GENERATED_VALUES = 20_000_000


def _integer(value: int, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    return int(value)


def _returns(prices: pd.DataFrame) -> np.ndarray:
    # Transform each partition independently; no return straddles a split.
    values = np.ascontiguousarray(prices.to_numpy(dtype=float))
    return np.diff(np.log(values), axis=0)


def _bounds(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "start": str(frame.index[0]),
        "end": str(frame.index[-1]),
        "prices": len(frame),
        "returns": len(frame) - 1,
    }


def _ranges(n_observations: int, folds: int, embargo_rows: int) -> tuple[list[tuple[int, int]], int]:
    """Reserve the last fifth, expand through non-overlapping validation blocks."""
    terminal_start = (4 * n_observations) // 5
    first_validation = max(31 + embargo_rows, (2 * n_observations) // 5)
    if terminal_start >= n_observations or terminal_start <= first_validation:
        raise ValueError("Not enough observations for rolling selection and a final holdout.")
    edges = np.linspace(first_validation, terminal_start, folds + 1, dtype=int).tolist()
    ranges = list(zip(edges[:-1], edges[1:], strict=True))
    if min([right - left - 1 for left, right in ranges] + [n_observations - terminal_start - 1]) < 10:
        raise ValueError("Each validation/final block needs at least 11 prices; use fewer folds or more observations.")
    return ranges, terminal_start


def _selection_score(metrics: dict[str, float]) -> float:
    present = [(name, weight) for name, weight in _SCORE_WEIGHTS.items() if name in metrics]
    value = sum(weight * metrics[name] / (2 if name in _CORRELATION_METRICS else 1)
                for name, weight in present)
    return float(value / sum(weight for _, weight in present))


def _matched_windows(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Use disjoint windows plus one end-aligned window when needed.

    Every realized observation contributes; the final window can overlap its
    predecessor, so these windows must not be treated as independent samples.
    """
    starts = list(range(0, len(returns) - horizon + 1, horizon))
    terminal_start = len(returns) - horizon
    if starts[-1] != terminal_start:
        starts.append(terminal_start)
    return np.stack([returns[start:start + horizon] for start in starts])


def _full_block_fidelity(train: np.ndarray, holdout: np.ndarray, paths: np.ndarray) -> dict[str, float]:
    """Marginal/tail comparisons use all observed returns, not the first window.

    For lag, leverage and regime diagnostics, compare windows of the same
    horizon to reduce differing-length bias; do not join independent paths.
    """
    metrics = benchmark_fidelity(holdout, paths, train)
    realized = _matched_windows(holdout, paths.shape[1])
    lag = min(20, paths.shape[1] - 1)
    for key, squared in (("return_acf_mae", False), ("squared_return_acf_mae", True)):
        metrics[key] = float(np.abs(
            _lag_correlations(realized, lag, squared=squared) - _lag_correlations(paths, lag, squared=squared)
        ).mean())
    metrics["leverage_mae"] = float(np.abs(_leverage(realized) - _leverage(paths)).mean())
    frequency_errors = []
    transition_errors = []
    for asset in range(holdout.shape[1]):
        thresholds = volatility_thresholds(pd.Series(train[:, asset]))
        real_frequency, real_transition = _regime_signature(realized[:, :, asset], thresholds)
        synth_frequency, synth_transition = _regime_signature(paths[:, :, asset], thresholds)
        frequency_errors.append(float(np.abs(real_frequency - synth_frequency).mean()))
        transition_errors.append(float(np.abs(real_transition - synth_transition).mean()))
    metrics["regime_frequency_mae"] = float(np.mean(frequency_errors))
    metrics["regime_transition_mae"] = float(np.mean(transition_errors))
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite fidelity diagnostics.")
    return metrics


def _stats(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(tuple(values), dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "p05": float(np.quantile(array, 0.05)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _summary(rows: list[dict[str, Any]], field: str = "metrics") -> dict[str, dict[str, float]]:
    keys = sorted({key for row in rows for key in row.get(field, {})})
    return {key: _stats(row[field][key] for row in rows if key in row.get(field, {})) for key in keys}


def _fit_evidence(model: Any) -> dict[str, Any]:
    """Record publicly exposed parameters without guessing optimizer convergence."""
    evidence: dict[str, Any] = {
        "optimizer_convergence": "not_reported_by_adapter",
    }
    metadata = getattr(model, "metadata", None)
    if metadata is not None:
        evidence["model_version"] = str(getattr(metadata, "version", "unknown"))
    parameters = getattr(model, "parameters", None)
    if isinstance(parameters, list):
        fitted = [parameter.to_dict() for parameter in parameters if hasattr(parameter, "to_dict")]
        if len(fitted) == len(parameters):
            evidence["parameters"] = fitted
    degrees = getattr(model, "degrees_of_freedom", None)
    if isinstance(degrees, (float, int)):
        evidence["degrees_of_freedom"] = float(degrees)
    return evidence


def _factory(name: str, seed: int, horizon: int) -> Any:
    if name == "kronos":
        raise ValueError("Kronos requires dated context and verified checkpoint provenance; use a local adapter.")
    extra = {"sequence_length": horizon} if name in {"conditional-diffusion", "wgan-gp"} else {}
    return get_model(name, seed=seed, **extra)


def _evaluate(
    name: str,
    seed: int,
    train: np.ndarray,
    holdout: np.ndarray,
    n_paths: int,
    horizon: int,
    model_factory: Callable[[str, int], Any] | None,
    *,
    final: bool = False,
) -> dict[str, Any]:
    start = perf_counter()
    run: dict[str, Any] = {"model": name, "seed": seed}
    try:
        model = _factory(name, seed, horizon) if model_factory is None else model_factory(name, seed)
        model.fit(train.copy())
        run["fit_seconds"] = float(perf_counter() - start)
        paths = np.asarray(model.generate(n_paths, horizon, seed=seed), dtype=float)
        if paths.shape != (n_paths, horizon, train.shape[1]) or not np.isfinite(paths).all():
            raise ValueError("Generated paths have invalid dimensions or non-finite values.")
        metrics = _full_block_fidelity(train, holdout, paths)
        run.update({
            "status": "ok", "metrics": metrics, "score": _selection_score(metrics),
            "fit": _fit_evidence(model),
        })
        if final:
            # This diagnostic uses the real training prefix only; it does not
            # participate in selection and never runs for the losing candidates.
            utility = training_utility(train, paths, holdout, seed=seed)
            run["utility"] = {f"{source}_{key}": value for source, values in utility.items()
                              for key, value in values.items()}
    except (ValueError, TypeError, RuntimeError, ArithmeticError, KeyError, ImportError, np.linalg.LinAlgError) as exc:
        run = {
            "model": name, "seed": seed, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    run["elapsed_seconds"] = float(perf_counter() - start)
    return run


def run_blind_benchmark(
    prices: pd.DataFrame,
    model_names: Iterable[str],
    *,
    seed: int = 42,
    n_paths: int = 12,
    horizon: int = 20,
    folds: int = 3,
    embargo_rows: int = 1,
    seed_count: int = 3,
    model_factory: Callable[[str, int], Any] | None = None,
    evaluate_final: bool = True,
    expected_selection_manifest_sha256: str | None = None,
    expected_selected: str | None = None,
) -> dict[str, Any]:
    """Evaluate fixed candidates on expanding validation folds, then only the winner.

    Approximately 40% of prices seed the first train fold and the terminal 20%
    are held aside. Expanding folds never consume future validation/terminal
    data during fitting. The same effective path horizon and seeds apply to each
    candidate. If requested horizon exceeds the smallest available block, the
    effective horizon is reduced and both values are returned. Incomplete
    candidates are ineligible regardless of their successful scores.

    Use evaluate_final=False for an explicit selection-only stage and later
    supply the expected manifest hash and selected name before evaluating the
    terminal block. This rejects changed configurations or a changed winner.
    Repeated calls are **not** a sealed test: the caller must predeclare a
    protocol and not tune from previously observed terminal results. Runtime
    durations are informational and excluded from the selection fingerprint.
    """
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] < 1:
        raise ValueError("Use a non-empty DataFrame of aligned close prices.")
    if (
        isinstance(prices.index, pd.MultiIndex) or not prices.index.is_unique or prices.index.hasnans
        or not prices.index.is_monotonic_increasing or prices.columns.has_duplicates
        or len(set(map(str, prices.columns))) != prices.shape[1]
    ):
        raise ValueError("Price rows must be ordered, unique and non-missing with unique asset names.")
    seed = _integer(seed, "seed", 0, 2**32 - 1)
    n_paths = _integer(n_paths, "n_paths", 2, 200)
    horizon = _integer(horizon, "horizon", 10, 252)
    folds = _integer(folds, "folds", 2, 8)
    embargo_rows = _integer(embargo_rows, "embargo_rows", 0, 252)
    seed_count = _integer(seed_count, "seed_count", 2, 8)
    if not isinstance(evaluate_final, bool):
        raise ValueError("evaluate_final must be a boolean.")
    if isinstance(model_names, str):
        raise ValueError("Provide an iterable of model names, not a single string.")
    names = tuple(model_names)
    if not 1 <= len(names) <= 12 or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Specify between one and twelve distinct named model candidates.")
    if len({name.strip().lower() for name in names}) != len(names):
        raise ValueError("Model candidates must be distinct.")
    # Read the minimum structural information needed to allocate chronological
    # partitions. No terminal prices are used to calculate the selection hash,
    # fit, diagnostics or rank.
    ranges, terminal_start = _ranges(len(prices), folds, embargo_rows)
    effective_horizon = min(horizon, *(end - start - 1 for start, end in ranges), len(prices) - terminal_start - 1)
    if n_paths * effective_horizon * prices.shape[1] * seed_count * (len(names) * folds + 1) > _MAX_GENERATED_VALUES:
        raise ValueError("Benchmark exceeds its generation budget; reduce paths, candidates, assets or folds.")
    development = prices.iloc[:terminal_start]
    development_values = development.to_numpy(dtype=float)
    if not np.isfinite(development_values).all() or (development_values <= 0).any():
        raise ValueError("Development prices must be finite, strictly positive aligned closes.")
    seeds = tuple((seed + offset) % (2**32) for offset in range(seed_count))
    weights = {key: weight for key, weight in _SCORE_WEIGHTS.items()
               if key != "cross_asset_correlation_mae" or prices.shape[1] > 1}
    protocol: dict[str, Any] = {
        "version": _PROTOCOL_VERSION,
        "models": list(names), "seeds": list(seeds), "fold_count": folds, "n_paths": n_paths,
        "requested_horizon": horizon, "effective_horizon": effective_horizon, "embargo_rows": embargo_rows,
        "score_weights": {key: value / sum(weights.values()) for key, value in weights.items()},
        "correlation_error_divisor": 2,
        "tie_break": "lexicographic model name",
        "development_start": str(development.index[0]),
        "development_end": str(development.index[-1]),
        "development_fingerprint": dataframe_fingerprint(development),
        "development_rows": len(development),
        "custom_model_factory": model_factory is not None,
    }
    protocol["selection_manifest_sha256"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if (expected_selection_manifest_sha256 is not None
            and expected_selection_manifest_sha256 != protocol["selection_manifest_sha256"]):
        raise ValueError("Selection manifest changed; freeze a new selection before final evaluation.")
    by_candidate: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    fold_reports = []
    for number, (left, right) in enumerate(ranges, 1):
        training_prices = development.iloc[:left - embargo_rows]
        validation_prices = development.iloc[left:right]
        train, validation = _returns(training_prices), _returns(validation_prices)
        runs = []
        for name in names:
            for run_seed in seeds:
                run = _evaluate(name, run_seed, train, validation, n_paths, effective_horizon, model_factory)
                runs.append(run)
                by_candidate[name].append(run)
        fold_reports.append({
            "fold": number,
            "train": _bounds(training_prices),
            "validation": _bounds(validation_prices),
            "embargo_rows": embargo_rows,
            "matched_validation_windows": len(_matched_windows(validation, effective_horizon)),
            "tail_evidence": _tail_evidence(len(validation)),
            "runs": runs,
        })
    ranking: list[dict[str, Any]] = []
    for name, rows in by_candidate.items():
        successful = [row for row in rows if row["status"] == "ok"]
        complete = len(successful) == len(rows)
        scores = _stats(row["score"] for row in successful) if successful else None
        ranking.append({
            "model": name, "status": "eligible" if complete else "failed",
            "successful_runs": len(successful), "attempted_runs": len(rows),
            "validation_score": scores["mean"] if complete and scores else None,
            "validation_score_std": scores["std"] if complete and scores else None,
            "score_distribution": scores,
            "validation_metrics": _summary(successful),
        })
    ranking.sort(key=lambda item: (item["validation_score"] is None,
                                  item["validation_score"] or 0.0, item["model"]))
    selected = str(ranking[0]["model"]) if ranking[0]["status"] == "eligible" else None
    if expected_selected is not None and expected_selected != selected:
        raise ValueError("Validation winner changed; freeze a new selection before final evaluation.")
    final_report: dict[str, Any] = {"status": "not_run", "model": selected}
    if selected is not None and evaluate_final:
        # The terminal price values are not accessed until after selection.
        final_train_prices = development.iloc[:len(development) - embargo_rows]
        final_prices = prices.iloc[terminal_start:]
        final_values = final_prices.to_numpy(dtype=float)
        if not np.isfinite(final_values).all() or (final_values <= 0).any():
            raise ValueError("Final prices must be finite, strictly positive aligned closes.")
        train, final_returns = _returns(final_train_prices), _returns(final_prices)
        final_runs = [_evaluate(selected, run_seed, train, final_returns, n_paths, effective_horizon,
                                model_factory, final=True) for run_seed in seeds]
        successful = [row for row in final_runs if row["status"] == "ok"]
        final_report = {
            "status": "ok" if len(successful) == len(final_runs) else "failed",
            "model": selected,
            "train": _bounds(final_train_prices),
            "holdout": _bounds(final_prices),
            "holdout_fingerprint": dataframe_fingerprint(final_prices),
            "matched_holdout_windows": len(_matched_windows(final_returns, effective_horizon)),
            "runs": final_runs,
            "metrics": _summary(successful),
            "utility": _summary(successful, "utility"),
            "tail_evidence": _tail_evidence(len(final_returns)),
        }
    notes = [
        "Selection uses validation metrics only; incomplete candidates cannot win.",
        "All realized observations contribute to marginal/tail metrics; temporal comparisons use matched-horizon "
        "windows, including an overlapping end window when needed.",
        "Only the preselected winner is fit again on the development prefix and evaluated on terminal data.",
        "The final block is not a persistent secret. Repeated calls or revising candidates after seeing results "
        "invalidate a blind-test claim; use a newly collected holdout.",
        "Tail estimates are descriptive. Empirical seed/fold spreads are not confidence intervals; "
        "folds have overlapping training histories and returns may be dependent.",
        "Scores are a predeclared fidelity objective, not an investment recommendation or performance forecast.",
        "Timing measures actual work; adapter convergence remains unknown unless explicitly reported.",
    ]
    if effective_horizon != horizon:
        notes.append(f"Requested horizon {horizon} reduced to {effective_horizon} for matched comparisons.")
    if selected is None:
        notes.append("No candidate completed every validation run; the final holdout was not evaluated.")
    elif not evaluate_final:
        notes.append("Selection only: terminal price values were not accessed. "
                     "Record the manifest hash and selected name before requesting final evaluation.")
    return {
        "assets": list(map(str, prices.columns)), "horizon": effective_horizon, "n_paths": n_paths,
        "protocol": protocol, "folds": fold_reports, "ranking": ranking, "selected": selected,
        "final": final_report, "notes": notes,
    }


def _tail_evidence(observations: int) -> dict[str, Any]:
    count = observations * 0.01
    return {
        "real_returns_per_asset": observations,
        "expected_1pct_tail_observations_per_asset": count,
        "status": "sparse_descriptive" if count < 20 else "descriptive",
        "note": "Expected count is a nominal sample-size diagnostic, not proof of independent tail events.",
    }
