"""Forecast comparison with pinned provenance and distinct marginal/joint scoring.

Hosted mode never downloads weights. External model inference is an explicit
local operation and results are only as trustworthy as the supplied provenance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..models.registry import get_model

_LEVELS = np.asarray([0.05, 0.5, 0.95])
_BASELINES = ("block-bootstrap", "student-t-garch")


@dataclass(frozen=True)
class ForecastProvenance:
    model_id: str
    weights_revision: str
    pretraining_cutoff: str
    cutoff_evidence: str
    weights_license: str

    def validate(self, training_end: Any) -> None:
        if (not self.model_id or not self.weights_revision or
                self.weights_revision.lower() in {"latest", "main", "master", "head"}):
            raise ValueError("A model ID and immutable weights revision are required.")
        if not self.cutoff_evidence.strip() or not self.weights_license.strip():
            raise ValueError("Record cutoff evidence and the weights license before evaluation.")
        cutoff = pd.Timestamp(self.pretraining_cutoff)
        end = pd.Timestamp(training_end)
        if pd.isna(cutoff) or pd.isna(end):
            raise ValueError("Training cutoff and training end must be valid timestamps.")
        if pd.to_datetime(cutoff, utc=True) > pd.to_datetime(end, utc=True):
            raise ValueError("Pretraining cutoff is later than the research training boundary.")
        if any(word in self.weights_license.lower() for word in ("unknown", "unverified")):
            raise ValueError("The weights license must be verified by the caller.")


def _validated(prices: pd.DataFrame, horizon: int, n_paths: int) -> pd.DataFrame:
    if (not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates
            or not prices.index.is_monotonic_increasing or prices.index.hasnans
            or prices.columns.has_duplicates or len(prices) < 160 or not 1 <= prices.shape[1] <= 6):
        raise ValueError("Provide at least 160 dated aligned close rows with unique assets.")
    if not 2 <= horizon <= 30 or not 5 <= n_paths <= 100:
        raise ValueError("Horizon must be 2–30 and draws 5–100.")
    values = prices.astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values <= 0).any().any():
        raise ValueError("Closes must be finite and positive.")
    return values


def _origins(n: int, horizon: int) -> tuple[int, list[int]]:
    boundary = int(n * .7)
    origins = list(range(boundary, n - horizon + 1, horizon))
    if not origins:
        raise ValueError("The test set is shorter than the forecast horizon.")
    # Cap work; retain every consecutive complete block up to 12.
    return boundary, origins[:12]


def marginal_scores(quantiles: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    """Score 5/50/95 marginal quantiles. No joint distribution implied."""
    target = np.asarray(observed, dtype=float)
    forecast = np.asarray(quantiles, dtype=float)
    if (target.ndim != 2 or forecast.shape != (3, *target.shape)
            or not np.isfinite(target).all() or not np.isfinite(forecast).all()
            or (np.diff(forecast, axis=0) < 0).any()):
        raise ValueError("Expected finite noncrossing 5/50/95 quantiles matching (horizon, assets).")
    errors = target[None] - forecast
    losses = np.maximum(_LEVELS[:, None, None] * errors, (_LEVELS[:, None, None] - 1) * errors)
    return {
        "pinball_loss": float(losses.mean()),
        "median_absolute_error": float(np.abs(errors[1]).mean()),
        "interval_90_coverage": float(((target >= forecast[0]) & (target <= forecast[2])).mean()),
        "interval_90_width": float((forecast[2] - forecast[0]).mean()),
    }


def path_scores(paths: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    """Empirical marginal CRPS plus energy score across complete joint paths."""
    target = np.asarray(observed, dtype=float)
    forecast = np.asarray(paths, dtype=float)
    if (target.ndim != 2 or forecast.ndim != 3 or forecast.shape[1:] != target.shape
            or len(forecast) < 2 or not np.isfinite(forecast).all() or not np.isfinite(target).all()):
        raise ValueError("Provide finite draws shaped (paths, horizon, assets).")
    n = len(forecast)
    sorted_paths = np.sort(forecast, axis=0)
    coefficients = (2 * np.arange(1, n + 1) - n - 1)[:, None, None]
    crps = np.abs(forecast - target).mean(axis=0) - (coefficients * sorted_paths).sum(axis=0) / n**2
    flattened = forecast.reshape(n, -1)
    truth = target.ravel()
    energy = np.linalg.norm(flattened - truth, axis=1).mean()
    energy -= .5 * np.linalg.norm(flattened[:, None, :] - flattened[None, :, :], axis=2).mean()
    out = marginal_scores(np.quantile(forecast, _LEVELS, axis=0), target)
    out.update(crps=float(np.maximum(crps, 0).mean()), energy_score=float(max(energy, 0)))
    return out


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {key: float(np.mean([row["scores"][key] for row in rows])) for key in rows[0]["scores"]}


def _compare(
    prices: pd.DataFrame, forecast: Callable[[pd.DataFrame, pd.DatetimeIndex, int, int], np.ndarray],
    *, horizon: int, n_paths: int, seed: int, kind: str,
) -> dict[str, Any]:
    boundary, origins = _origins(len(prices), horizon)
    rows = []
    for number, origin in enumerate(origins):
        context = prices.iloc[:origin].copy()
        future = prices.iloc[origin:origin + horizon]
        observed = np.log(future.to_numpy() / context.iloc[-1].to_numpy())
        output = forecast(context, pd.DatetimeIndex(future.index), n_paths, seed + number)
        scores = path_scores(output, observed) if kind == "paths" else marginal_scores(output, observed)
        rows.append({
            "context_end": context.index[-1].isoformat(),
            "test_start": future.index[0].isoformat(), "test_end": future.index[-1].isoformat(),
            "scores": scores,
        })
    return {
        "kind": kind, "training_end": prices.index[boundary - 1].isoformat(),
        "test_start": prices.index[boundary].isoformat(), "horizon": horizon,
        "origins": len(rows), "metrics": _summarize(rows), "windows": rows,
    }


def evaluate_external_forecaster(
    prices: pd.DataFrame,
    forecast: Callable[[pd.DataFrame, pd.DatetimeIndex, int, int], np.ndarray],
    provenance: ForecastProvenance, *, kind: str, horizon: int = 10,
    n_paths: int = 20, seed: int = 42,
) -> dict[str, Any]:
    """Local adapter contract for caller-loaded model weights.

    Forecast receives only preceding closes, observed future timestamps, draw
    count and seed; returns cumulative log-return paths or 5/50/95 quantiles
    relative to the last observed close. No refit on future values. A caller
    must audit the external predictor and independently verify supplied evidence.
    """
    prices = _validated(prices, horizon, n_paths)
    if kind not in {"paths", "quantiles"}:
        raise ValueError("kind must be paths or quantiles.")
    provenance.validate(prices.index[int(len(prices) * .7) - 1])
    result = _compare(prices, forecast, horizon=horizon, n_paths=n_paths, seed=seed, kind=kind)
    result.update(
        model=provenance.model_id, provenance=asdict(provenance),
        evidence="caller-supplied cutoff and license; not independently certified by SynthMarket",
    )
    return result


def foundation_arena(
    prices: pd.DataFrame, *, seed: int = 42, horizon: int = 10, n_paths: int = 20,
) -> dict[str, Any]:
    """Compare two real statistical estimators and expose external model eligibility."""
    prices = _validated(prices, horizon, n_paths)
    boundary, _ = _origins(len(prices), horizon)
    train = np.diff(np.log(prices.iloc[:boundary].to_numpy()), axis=0)
    reports: list[dict[str, Any]] = []
    for name in _BASELINES:
        model = get_model(name, seed=seed).fit(train.copy())

        def forecast(
            context: pd.DataFrame, dates: pd.DatetimeIndex, draws: int, rng_seed: int, fitted: Any = model,
        ) -> np.ndarray:
            # Generator was fitted once; each origin's relative forecast begins
            # at its currently observed close. No candidate is tuned on tests.
            return np.cumsum(fitted.generate(draws, len(dates), seed=rng_seed), axis=1)

        result = _compare(prices, forecast, kind="paths", horizon=horizon, n_paths=n_paths, seed=seed)
        result.update(model=name, status="evaluated")
        reports.append(result)
    return {
        "assets": list(map(str, prices.columns)), "horizon": horizon, "n_paths": n_paths,
        "models": reports,
        "external": [
            {"model": "Kronos", "status": "local-only", "forecast_kind": "paths",
             "reason": "Pinned official predictor, independently verified cutoff and weights license required."},
            {"model": "TimesFM", "status": "local-only", "forecast_kind": "quantiles",
             "reason": "Supply authorized weights and cutoff evidence. Marginal quantiles are not joint paths. "
                       "Self-hosted 3.0 weights restrict production/commercial use."},
        ],
        "assumptions": [
            "Predeclared baselines fitted on the first 70% of closes only; later context is observed sequentially.",
            "Scores use cumulative log returns relative to each origin, not absolute price fit.",
            "Nonoverlapping forecast blocks; at most twelve. Coverage is descriptive, not a guarantee.",
            "External predictors, WGAN and diffusion weights are not evaluated in hosted mode. "
            "No external model superiority or investment performance is claimed.",
        ],
    }
