"""Training-only variance-targeted GARCH/DCC and prequential scenario diagnostics.

Gaussian DCC(1,1) is a conditional covariance baseline, not a forecast guarantee.
A rolling calibration split is fixed before the untouched evaluation split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

MAX_ASSETS = 6
MAX_ROWS = 2000
_MAX_PERSISTENCE = 0.995
_VAR_FLOOR = 1e-12
_LEVELS = (0.8, 0.9, 0.95)


@dataclass(frozen=True)
class _Marginal:
    mean: float
    omega: float
    alpha: float
    beta: float
    initial_variance: float
    status: str
    optimizer_success: bool
    objective: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "omega": self.omega,
            "alpha": self.alpha,
            "beta": self.beta,
            "persistence": self.alpha + self.beta,
            "initial_variance": self.initial_variance,
            "status": self.status,
            "optimizer_success": self.optimizer_success,
            "objective": self.objective,
            "objective_definition": "Training Gaussian NLL on standardized marginal, excluding constant.",
        }


def _variance_sequence(residual: np.ndarray, omega: float, alpha: float, beta: float, initial: float) -> np.ndarray:
    """Variance h[t] uses residuals only through t-1, plus the next variance."""
    increments = np.r_[initial, omega + alpha * residual**2]
    return lfilter([1.0], [1.0, -beta], increments)


def _fit_marginal(returns: np.ndarray) -> _Marginal:
    mean = float(np.mean(returns))
    centered = returns - mean
    initial = max(float(np.mean(centered**2)), _VAR_FLOOR)
    standardized = centered / np.sqrt(initial)

    def objective(params: np.ndarray) -> float:
        alpha, beta = map(float, params)
        if min(alpha, beta) < 0 or alpha + beta >= 1:
            return 1e20
        var = _variance_sequence(standardized, 1 - alpha - beta, alpha, beta, 1)[:-1]
        return float(0.5 * np.sum(np.log(var) + standardized**2 / var))

    baseline = objective(np.zeros(2))
    if float(np.var(centered)) <= _VAR_FLOOR:
        return _Marginal(mean, initial, 0.0, 0.0, initial, "constant_variance", False, baseline)

    result = minimize(
        objective,
        np.array([0.08, 0.85]),
        method="SLSQP",
        bounds=[(0, _MAX_PERSISTENCE)] * 2,
        constraints=[{"type": "ineq", "fun": lambda p: _MAX_PERSISTENCE - p.sum()}],
        options={"maxiter": 100, "ftol": 1e-8},
    )
    params = np.asarray(result.x)
    valid = bool(
        result.success and np.isfinite(params).all()
        and np.min(params) >= 0 and params.sum() <= _MAX_PERSISTENCE + 1e-9
        and np.isfinite(result.fun) and result.fun <= baseline + 1e-7
    )
    if not valid:
        return _Marginal(mean, initial, 0.0, 0.0, initial, "constant_fallback", bool(result.success), baseline)
    alpha, beta = map(float, params)
    return _Marginal(
        mean, initial * (1 - alpha - beta), alpha, beta, initial,
        "estimated", True, float(result.fun),
    )


def _correlation(q: np.ndarray) -> np.ndarray:
    """Normalize positive definite Q matrices; vectorized over leading axes."""
    sd = np.sqrt(np.maximum(np.diagonal(q, axis1=-2, axis2=-1), _VAR_FLOOR))
    return q / (sd[..., :, None] * sd[..., None, :])


def _target_q(z: np.ndarray) -> np.ndarray:
    second_moment = z.T @ z / len(z)
    # Strictly positive target, even if an instrument is flat or perfectly correlated.
    scale = np.sqrt(np.maximum(np.diag(second_moment), _VAR_FLOOR))
    target = second_moment / np.outer(scale, scale)
    np.fill_diagonal(target, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(target)
    regularized = (eigenvectors * np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
    return _correlation(regularized)


def _q_sequence(z: np.ndarray, target: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """DCC Q[t] is conditioned only on z before t, including a final next Q."""
    updates = np.empty((len(z) + 1, *target.shape), dtype=float)
    updates[0] = target
    updates[1:] = (1 - alpha - beta) * target + alpha * z[:, :, None] * z[:, None, :]
    return lfilter([1.0], [1.0, -beta], updates, axis=0)


def _rolling_correlation(returns: np.ndarray) -> np.ndarray:
    return _target_q(returns - returns.mean(axis=0))


def _correlation_nll(z: np.ndarray, correlation: np.ndarray) -> np.ndarray:
    sign, logdet = np.linalg.slogdet(correlation)
    if np.any(sign <= 0):
        raise ValueError("Correlation matrix lost positive definiteness.")
    solved = np.linalg.solve(correlation, z[..., None])[..., 0]
    return 0.5 * (logdet + np.sum(z * solved, axis=-1))


@dataclass(frozen=True)
class _DCC:
    alpha: float
    beta: float
    status: str
    optimizer_success: bool
    objective: float
    constant_objective: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "persistence": self.alpha + self.beta,
            "status": self.status,
            "optimizer_success": self.optimizer_success,
            "objective": self.objective,
            "constant_objective": self.constant_objective,
            "objective_definition": "Training Gaussian correlation NLL; same standardized residuals.",
        }


def _fit_dcc(z: np.ndarray, target: np.ndarray) -> _DCC:
    def objective(params: np.ndarray) -> float:
        alpha, beta = map(float, params)
        if min(alpha, beta) < 0 or alpha + beta >= 1:
            return 1e20
        correlation = _correlation(_q_sequence(z, target, alpha, beta)[:-1])
        return float(np.sum(_correlation_nll(z, correlation)))

    baseline = objective(np.zeros(2))
    if z.shape[1] == 1:
        return _DCC(0, 0, "not_applicable_single_asset", False, baseline, baseline)

    result = minimize(
        objective,
        np.array([0.04, 0.90]),
        method="SLSQP",
        bounds=[(0, _MAX_PERSISTENCE)] * 2,
        constraints=[{"type": "ineq", "fun": lambda p: _MAX_PERSISTENCE - p.sum()}],
        options={"maxiter": 100, "ftol": 1e-7},
    )
    params = np.asarray(result.x)
    valid = bool(
        result.success and np.isfinite(params).all()
        and np.min(params) >= 0 and params.sum() <= _MAX_PERSISTENCE + 1e-9
        and np.isfinite(result.fun) and result.fun <= baseline + 1e-7
    )
    if not valid:
        return _DCC(0, 0, "constant_fallback", bool(result.success), baseline, baseline)
    alpha, beta = map(float, params)
    status = "estimated_constant_boundary" if alpha < 1e-10 else "estimated"
    return _DCC(alpha, beta, status, True, float(result.fun), baseline)


def _average_offdiag(matrix: np.ndarray) -> float | None:
    if len(matrix) < 2:
        return None
    upper = matrix[np.triu_indices(len(matrix), k=1)]
    return float(np.mean(upper))


def _forecast_scale(
    variance: np.ndarray,
    q: np.ndarray,
    marginals: list[_Marginal],
    dcc: _DCC,
    target: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Approximate horizon standard deviation of a geometric equal-weight basket.

    Iterate expected GARCH variance and approximate expected DCC Q using the
    current R for the innovation outer product. There is no cross-time covariance
    under the fitted constant-mean, martingale-difference innovation model.
    """
    variance = variance.copy()
    q = q.copy()
    omega = np.array([m.omega for m in marginals])
    persistence = np.array([m.alpha + m.beta for m in marginals])
    total_variance = np.zeros(len(variance))
    for _ in range(horizon):
        correlation = _correlation(q)
        sd = np.sqrt(variance)
        total_variance += np.sum(correlation * sd[:, :, None] * sd[:, None, :], axis=(1, 2)) / sd.shape[1]**2
        variance = omega + persistence * variance
        q = (1 - dcc.alpha - dcc.beta) * target + dcc.alpha * correlation + dcc.beta * q
    return np.sqrt(np.maximum(total_variance, _VAR_FLOOR))


def _calibrated_bands(
    returns: np.ndarray,
    h: np.ndarray,
    q: np.ndarray,
    marginals: list[_Marginal],
    dcc: _DCC,
    target: np.ndarray,
    train_end: int,
    calibration_end: int,
    horizon: int,
) -> dict[str, Any]:
    """Use only complete calibration windows; evaluate never-overlapping partitions."""
    n = len(returns)
    calibration = np.arange(train_end, calibration_end - horizon + 1)
    holdout = np.arange(calibration_end, n - horizon + 1)
    origins = np.r_[calibration, holdout, n]
    expected = horizon * float(np.mean([m.mean for m in marginals]))
    scales = _forecast_scale(h[origins], q[origins], marginals, dcc, target, horizon)
    cumulative = np.r_[0.0, np.cumsum(np.mean(returns, axis=1))]
    observed = cumulative[origins[:-1] + horizon] - cumulative[origins[:-1]]
    scores = np.abs(observed - expected) / scales[:-1]
    calib_scores = scores[:len(calibration)]
    test_scores = scores[len(calibration):]
    sorted_scores = np.sort(calib_scores)
    levels: list[dict[str, Any]] = []
    for level in _LEVELS:
        # Split conformal order-statistic convention, without a guarantee for dependent windows.
        rank = int(math.ceil((len(sorted_scores) + 1) * level))
        finite = rank <= len(sorted_scores)
        multiplier = float(sorted_scores[rank - 1]) if finite else None
        hits = int(np.sum(test_scores <= multiplier)) if multiplier is not None else None
        half_width = multiplier * float(scales[-1]) if multiplier is not None else None
        levels.append({
            "confidence": level,
            "band_multiplier": multiplier,
            "order_statistic_rank": rank,
            "calibration_windows": len(calibration),
            "holdout_windows": len(holdout),
            "holdout_covered": hits,
            "holdout_coverage": hits / len(holdout) if hits is not None else None,
            "latest_lower": expected - half_width if half_width is not None else None,
            "latest_upper": expected + half_width if half_width is not None else None,
            "status": "available" if finite else "insufficient_calibration_windows",
        })
    return {
        "target": "cumulative geometric equal-weight log return",
        "horizon": horizon,
        "calibration_windows": len(calibration),
        "holdout_windows": len(holdout),
        "nonoverlapping_calibration_windows": (calibration_end - train_end) // horizon,
        "nonoverlapping_holdout_windows": (n - calibration_end) // horizon,
        "latest_center": expected,
        "latest_scale": float(scales[-1]),
        "levels": levels,
        "caveat": (
            "Prequential bands use only prior observations at each origin. Horizon windows overlap; "
            "serial dependence, changing regimes and limited samples invalidate an exchangeability-based "
            "coverage guarantee. Unavailable upper order statistics are not extrapolated."
        ),
    }


def _quantiles(values: np.ndarray, axis: int | None = None) -> dict[str, Any]:
    quantiles = (0.05, 0.25, 0.5, 0.75, 0.95)
    return {f"p{int(level * 100):02d}": np.quantile(values, level, axis=axis).tolist() for level in quantiles}


def _scenario(
    h: np.ndarray,
    q: np.ndarray,
    marginals: list[_Marginal],
    dcc: _DCC,
    target: np.ndarray,
    shock: np.ndarray,
    shock_date: str,
    *,
    rng: np.random.Generator,
    horizon: int,
    n_paths: int,
) -> dict[str, Any]:
    """Simulate conditional Gaussian log returns and overlay one training-day shock."""
    mean = np.array([m.mean for m in marginals])
    omega = np.array([m.omega for m in marginals])
    alpha = np.array([m.alpha for m in marginals])
    beta = np.array([m.beta for m in marginals])
    variance = np.broadcast_to(h, (n_paths, len(mean))).copy()
    q_paths = np.broadcast_to(q, (n_paths, *q.shape)).copy()
    basket = np.empty((n_paths, horizon))
    for step in range(horizon):
        correlation = _correlation(q_paths)
        normal = rng.standard_normal((n_paths, len(mean), 1))
        standardized = (np.linalg.cholesky(correlation) @ normal)[..., 0]
        residual = standardized * np.sqrt(variance)
        basket[:, step] = np.mean(mean + residual, axis=1)
        variance = omega + alpha * residual**2 + beta * variance
        q_paths = (
            (1 - dcc.alpha - dcc.beta) * target
            + dcc.alpha * standardized[:, :, None] * standardized[:, None, :]
            + dcc.beta * q_paths
        )
    cumulative = np.c_[np.zeros(n_paths), np.cumsum(basket, axis=1)]
    stressed = cumulative.copy()
    stressed[:, 1:] += float(np.mean(shock))
    with np.errstate(over="ignore", under="ignore"):
        equity, stress_equity = np.exp(cumulative), np.exp(stressed)
    if any(not np.isfinite(path).all() or np.min(path) == 0 for path in (equity, stress_equity)):
        raise ValueError("Simulated price scale exceeds numeric bounds; use prices without extreme jumps.")
    drawdown = np.max(1 - equity / np.maximum.accumulate(equity, axis=1), axis=1)
    stress_drawdown = np.max(1 - stress_equity / np.maximum.accumulate(stress_equity, axis=1), axis=1)
    return {
        "horizon": horizon,
        "n_paths": n_paths,
        "basket": "geometric equal-weight, no costs",
        "equity_fan": _quantiles(equity, axis=0),
        "terminal_return": _quantiles(equity[:, -1] - 1),
        "maximum_drawdown": _quantiles(drawdown),
        "loss_fraction": float(np.mean(equity[:, -1] < 1)),
        "stressed_equity_fan": _quantiles(stress_equity, axis=0),
        "stressed_terminal_return": _quantiles(stress_equity[:, -1] - 1),
        "stressed_maximum_drawdown": _quantiles(stress_drawdown),
        "empirical_shock": {
            "training_date": shock_date,
            "asset_log_returns": shock.tolist(),
            "basket_simple_return": float(np.expm1(np.mean(shock))),
            "method": "Worst training basket day, added once at the start to identical paths; no refit or reweighting.",
        },
    }


def dynamic_scenario_report(
    prices: pd.DataFrame,
    *,
    seed: int = 42,
    horizon: int = 20,
    n_paths: int = 50,
) -> dict[str, Any]:
    """Fit Gaussian GARCH and DCC on training returns; validate the held-out dependence.

    Data must be aligned, strictly ordered positive closes. The 60/20/20 split
    operates on chronological returns indexed by their endpoint. In calibration
    and holdout, prior observed returns update state but never refit parameters.
    """
    if not isinstance(prices, pd.DataFrame) or not 160 <= len(prices) <= MAX_ROWS:
        raise ValueError("Provide 160 to 2000 aligned close observations.")
    if not 1 <= prices.shape[1] <= MAX_ASSETS or prices.columns.has_duplicates:
        raise ValueError("Provide one to six uniquely named assets.")
    assets = [str(column) for column in prices.columns]
    if len(set(assets)) != len(assets) or any(not name.strip() for name in assets):
        raise ValueError("Provide unique nonempty asset names.")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing or prices.index.hasnans:
        raise ValueError("Provide unique, increasing, nonmissing timestamps.")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32-1.")
    if not isinstance(n_paths, int) or isinstance(n_paths, bool) or not 10 <= n_paths <= 160:
        raise ValueError("n_paths must be an integer between 10 and 160.")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not 1 <= horizon <= 120:
        raise ValueError("horizon must be an integer between 1 and 120.")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError("All prices must be finite and strictly positive.")
    returns = np.diff(np.log(values), axis=0)
    if not np.isfinite(returns).all() or np.max(np.abs(returns)) > 10:
        raise ValueError("A close-to-close change exceeds the supported log-return range of ±10.")
    dates = [str(date) for date in prices.index[1:]]
    n = len(returns)
    train_end, calibration_end = int(n * 0.6), int(n * 0.8)
    if horizon > min(calibration_end - train_end, n - calibration_end):
        raise ValueError("horizon exceeds a complete calibration or holdout window; reduce horizon.")
    train = returns[:train_end]
    marginals = [_fit_marginal(train[:, asset]) for asset in range(prices.shape[1])]
    residual = returns - np.array([m.mean for m in marginals])
    h = np.stack([
        _variance_sequence(residual[:, i], m.omega, m.alpha, m.beta, m.initial_variance)
        for i, m in enumerate(marginals)
    ], axis=1)
    z = residual / np.sqrt(h[:-1])
    target = _target_q(z[:train_end])
    dcc = _fit_dcc(z[:train_end], target)
    q = _q_sequence(z, target, dcc.alpha, dcc.beta)
    correlations = _correlation(q)
    holdout_z = z[calibration_end:]
    holdout_r = correlations[calibration_end:-1]
    log_variances = 0.5 * np.sum(np.log(h[calibration_end:-1]), axis=1)
    constant = 0.5 * prices.shape[1] * math.log(2 * math.pi)
    dcc_loss = _correlation_nll(holdout_z, holdout_r) + log_variances + constant
    ccc_loss = _correlation_nll(holdout_z, np.broadcast_to(target, holdout_r.shape)) + log_variances + constant
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(correlations)))
    if not np.isfinite(minimum_eigenvalue) or minimum_eigenvalue <= 0:
        raise ValueError("Conditional correlations exceed the supported numerical conditioning range.")
    latest_sd = np.sqrt(h[-1])
    latest_covariance = correlations[-1] * np.outer(latest_sd, latest_sd)
    chart_indices = np.unique(np.linspace(0, n, min(n + 1, 140), dtype=int))
    series = []
    for i in chart_indices:
        prior = returns[max(0, i - 30):i]
        realized = _rolling_correlation(prior) if len(prior) >= 2 else None
        series.append({
            "date": dates[i] if i < n else "next",
            "as_of": str(prices.index[i]),
            "period": (
                "training_fit" if i < train_end else
                "calibration" if i < calibration_end else
                "holdout" if i < n else "next"
            ),
            "average_correlation": _average_offdiag(correlations[i]),
            "rolling_realized_average_correlation": _average_offdiag(realized) if realized is not None else None,
        })
    shock_index = int(np.argmin(np.mean(train, axis=1)))
    return {
        "assets": assets,
        "seed": seed,
        "split": {
            "unit": "endpoint-indexed close-to-close log returns",
            "counts": {"train": train_end, "calibration": calibration_end - train_end, "holdout": n - calibration_end},
            "train": {"start": dates[0], "end": dates[train_end - 1]},
            "calibration": {"start": dates[train_end], "end": dates[calibration_end - 1]},
            "holdout": {"start": dates[calibration_end], "end": dates[-1]},
        },
        "model": {
            "family": "variance-targeted Gaussian GARCH(1,1) / DCC(1,1)",
            "dcc": dcc.to_dict(),
            "marginals": [{"asset": name, **m.to_dict()} for name, m in zip(assets, marginals, strict=True)],
        },
        "dependence": {
            "constant_correlation": target.tolist(),
            "latest_correlation": correlations[-1].tolist(),
            "latest_covariance": latest_covariance.tolist(),
            "rolling_correlation": _rolling_correlation(returns[-30:]).tolist(),
            "rolling_window": 30,
            "series": series,
            "diagnostics": {
                "minimum_correlation_eigenvalue": minimum_eigenvalue,
                "minimum_latest_covariance_eigenvalue": float(np.min(np.linalg.eigvalsh(latest_covariance))),
                "latest_as_of": str(prices.index[-1]),
                "rolling_estimator": "30-return descriptive regularized centered sample correlations",
            },
        },
        "comparison": {
            "holdout_observations": len(holdout_z),
            "dcc": {"mean_gaussian_nll": float(np.mean(dcc_loss))},
            "constant": {"mean_gaussian_nll": float(np.mean(ccc_loss))},
            "dcc_minus_constant": float(np.mean(dcc_loss - ccc_loss)),
            "interpretation": "Lower Gaussian NLL is better on matched one-step holdout returns, not a trading result.",
        },
        "calibration": _calibrated_bands(returns, h, q, marginals, dcc, target, train_end, calibration_end, horizon),
        "scenario": _scenario(
            h[-1], q[-1], marginals, dcc, target, train[shock_index], dates[shock_index],
            rng=np.random.default_rng(seed), horizon=horizon, n_paths=n_paths,
        ),
        "assumptions": [
            "Model parameters and the historical shock use only the training partition.",
            "Training correlation history is an in-sample fit; it is not a real-time backtest.",
            "Calibration and holdout update filtered states only after each observation.",
            "The latest paths condition on all observations; no held-out results tune the model.",
            "Conditional Gaussian innovations with variance targeting do not model heavy tails or "
            "guarantee future fit.",
            "Horizon bands use a variance/correlation expectation approximation and an empirical order statistic.",
            "Scenario paths and frequencies are simulations, not predictions; the shock is an illustrative overlay.",
        ],
    }
