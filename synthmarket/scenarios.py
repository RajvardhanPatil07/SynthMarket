"""Transparent conditional-bootstrap scenarios and bounded reverse stress tests.

Inputs are aligned chronological log returns from a calibration period.
Scenarios are hypothetical shocks, not forecasts or calibrated liquidity models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

_MAX_PATH_VALUES = 1_000_000
_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


@dataclass(frozen=True)
class ScenarioConfig:
    """Controls for a conditional block bootstrap with systematic stress.

    crash_fraction is an additional cumulative loss factor over the horizon
    relative to the sampled path, not a guaranteed drawdown. crisis_correlation
    is a common-factor variance mixing weight, not a target Pearson correlation.
    liquidity_fraction represents available liquidity relative to normal;
    the terminal exit haircut is liquidation_bps / liquidity_fraction bps.
    """

    horizon: int = 30
    n_paths: int = 200
    crash_fraction: float = 0.20
    volatility_multiplier: float = 1.5
    crisis_correlation: float = 0.5
    liquidity_fraction: float = 0.5
    regime: str = "all"
    block_length: int = 5
    liquidation_bps: float = 10.0
    seed: int = 42

    def __post_init__(self) -> None:
        _validate_int("horizon", self.horizon, 1, 1000)
        _validate_int("n_paths", self.n_paths, 1, 5000)
        _validate_int("block_length", self.block_length, 1, 250)
        _validate_int("seed", self.seed, 0, 2**32 - 1)
        _validate_number("crash_fraction", self.crash_fraction, 0.0, 0.95)
        _validate_number("volatility_multiplier", self.volatility_multiplier, 0.0, 10.0)
        _validate_number("crisis_correlation", self.crisis_correlation, 0.0, 1.0)
        _validate_number("liquidity_fraction", self.liquidity_fraction, 0.05, 1.0)
        _validate_number("liquidation_bps", self.liquidation_bps, 0.0, 500.0)
        if self.liquidation_bps / self.liquidity_fraction >= 10_000.0:
            raise ValueError("The stressed liquidation haircut must be less than 100%.")
        if self.regime not in {"all", "low_vol", "medium_vol", "high_vol"}:
            raise ValueError("regime must be all, low_vol, medium_vol, or high_vol.")


@dataclass(frozen=True)
class ScenarioReport:
    """Scenario draws and daily rebalanced static-portfolio value paths."""

    config: ScenarioConfig
    log_returns: np.ndarray
    portfolio_equity: np.ndarray
    weights: np.ndarray
    eligible_blocks: int

    @property
    def max_drawdowns(self) -> np.ndarray:
        """Positive maximum drawdowns, including starting equity and exit."""
        return _drawdowns(self.portfolio_equity)

    def to_dict(self) -> dict[str, Any]:
        """Compact JSON-compatible fan, summary and assumptions (not full paths)."""
        terminal = self.portfolio_equity[:, -1] - 1.0
        drawdowns = self.max_drawdowns
        asset_terminal = np.expm1(self.log_returns.sum(axis=1))
        return {
            "config": {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in asdict(self.config).items()
            },
            "eligible_blocks": self.eligible_blocks,
            "weights": self.weights.tolist(),
            "liquidation_cost_bps": float(self.config.liquidation_bps / self.config.liquidity_fraction),
            "equity_fan": _quantile_dict(self.portfolio_equity, axis=0),
            "terminal_return": _quantile_dict(terminal),
            "maximum_drawdown": _quantile_dict(drawdowns),
            "loss_fraction": float(np.mean(terminal < 0.0)),
            "asset_terminal_return": _quantile_dict(asset_terminal, axis=0),
            "assumptions": [
                "Historical contiguous-block bootstrap from supplied calibration returns.",
                "Crash is an additional cumulative common loss factor, not an exact realized drawdown.",
                "Crisis correlation is a common-factor variance weight, not a target correlation.",
                "Static long-only weights, rebalanced daily without interim trading costs.",
                "Liquidity is an illustrative one-time terminal liquidation haircut, not a market depth model.",
                "Empirical frequencies are scenario frequencies, not forecast probabilities.",
            ],
        }


def generate_scenarios(
    log_returns: np.ndarray,
    config: ScenarioConfig | None = None,
    weights: np.ndarray | list[float] | None = None,
) -> ScenarioReport:
    """Sample contiguous return blocks, then add controllable hypothetical shocks.

    Rows are chronological observations and columns are assets. A 1D array
    represents one asset. At regime selection, candidates are sorted by
    cross-asset standardized RMS fluctuation over each complete block. Paths
    join multiple sampled blocks, preserving dependence within each block.
    """
    config = config or ScenarioConfig()
    base_returns, portfolio_weights, eligible = _sample_base(log_returns, config, weights)
    scenario_returns = base_returns + np.log1p(-config.crash_fraction) / config.horizon
    equity = _portfolio_equity(scenario_returns, portfolio_weights, config)
    return ScenarioReport(config, scenario_returns, equity, portfolio_weights, eligible)


def reverse_stress_test(
    log_returns: np.ndarray,
    config: ScenarioConfig | None = None,
    target_drawdown: float = 0.20,
    breach_probability: float = 0.50,
    max_crash_fraction: float = 0.60,
    grid_points: int = 31,
    weights: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Find the smallest tested systematic shock that breaches a drawdown hurdle.

    Uses common random numbers: all scenarios share the same historical
    draws, volatility, correlation and liquidation assumptions. The search
    varies only the crash fraction, ignoring config.crash_fraction. A finite
    ascending grid includes zero and the upper bound; no interpolation or
    extrapolation is implied. A breach is drawdown >= target_drawdown in
    at least breach_probability of paths, an empirical scenario frequency.
    """
    config = config or ScenarioConfig()
    _validate_number("target_drawdown", target_drawdown, 0.0, 1.0)
    _validate_number("breach_probability", breach_probability, 0.0, 1.0)
    _validate_number("max_crash_fraction", max_crash_fraction, 0.0, 0.95)
    _validate_int("grid_points", grid_points, 2, 101)
    if target_drawdown <= 0.0 or breach_probability <= 0.0:
        raise ValueError("target_drawdown and breach_probability must be positive.")

    base_returns, portfolio_weights, eligible = _sample_base(log_returns, config, weights)
    base_equity = _portfolio_equity(base_returns, portfolio_weights, config)
    timeline = np.arange(config.horizon + 1, dtype=float) / config.horizon
    grid = np.linspace(0.0, max_crash_fraction, grid_points) if max_crash_fraction else np.zeros(1)
    evaluated: list[dict[str, float]] = []
    minimum: float | None = None
    for crash in grid:
        # Uniform log drift multiplies every asset's gross return by the same
        # factor, so the daily rebalanced portfolio obeys this identity too.
        stressed_equity = base_equity * np.exp(np.log1p(-crash) * timeline)[None, :]
        drawdown = _drawdowns(stressed_equity)
        breaches = (drawdown >= target_drawdown) | np.isclose(drawdown, target_drawdown, rtol=1e-12, atol=0.0)
        frequency = float(np.mean(breaches))
        evaluated.append(
            {
                "crash_fraction": float(crash),
                "breach_fraction": frequency,
                "median_maximum_drawdown": float(np.median(drawdown)),
            }
        )
        if minimum is None and frequency >= breach_probability:
            minimum = float(crash)

    return {
        "status": "breached" if minimum is not None else "not_breached",
        "minimum_crash_fraction": minimum,
        "target_drawdown": float(target_drawdown),
        "required_breach_fraction": float(breach_probability),
        "max_crash_fraction": float(max_crash_fraction),
        "grid_resolution": float(max_crash_fraction / (grid_points - 1)),
        "evaluated": evaluated,
        "eligible_blocks": eligible,
        "n_paths": int(config.n_paths),
        "seed": int(config.seed),
        "assumptions": "Empirical grid search over common random paths; not a forecast or global optimum.",
    }


def _sample_base(
    log_returns: np.ndarray,
    config: ScenarioConfig,
    weights: np.ndarray | list[float] | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    rows = np.asarray(log_returns, dtype=float)
    if rows.ndim == 1:
        rows = rows[:, None]
    if rows.ndim != 2 or len(rows) < max(2, config.block_length) or rows.shape[1] < 1:
        raise ValueError("Provide aligned log returns for at least two rows and one complete block.")
    if not np.isfinite(rows).all():
        raise ValueError("Log returns must be finite.")
    if config.n_paths * config.horizon * rows.shape[1] > _MAX_PATH_VALUES:
        raise ValueError("Scenario is too large; reduce paths, horizon, or assets.")
    portfolio_weights = _normalise_weights(weights, rows.shape[1])
    means = rows.mean(axis=0)
    sigmas = rows.std(axis=0)
    centered = rows - means
    if not np.isfinite(centered).all() or not np.isfinite(sigmas).all():
        raise ValueError("Log returns have an unsupported numerical scale.")
    candidates = _eligible_starts(centered, sigmas, config)
    rng = np.random.default_rng(config.seed)
    n_blocks = (config.horizon + config.block_length - 1) // config.block_length
    starts = rng.choice(candidates, size=(config.n_paths, n_blocks))
    offsets = np.arange(config.block_length)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(config.n_paths, -1)
    resampled = centered[indices[:, : config.horizon]]
    common_factor = rng.standard_normal((config.n_paths, config.horizon, 1))
    residuals = (
        np.sqrt(1.0 - config.crisis_correlation) * resampled
        + np.sqrt(config.crisis_correlation) * common_factor * sigmas
    )
    base = means + config.volatility_multiplier * residuals
    if not np.isfinite(base).all():
        raise ValueError("Scenario generated non-finite returns; reduce stress controls.")
    return base, portfolio_weights, len(candidates)


def _eligible_starts(centered: np.ndarray, sigmas: np.ndarray, config: ScenarioConfig) -> np.ndarray:
    candidates = np.arange(len(centered) - config.block_length + 1)
    if config.regime == "all":
        return candidates
    # Block score uses standardized cross-asset fluctuations, avoiding bias
    # toward the asset with the greatest daily volatility.
    standardized = centered / np.where(sigmas > 0.0, sigmas, 1.0)
    energy = np.mean(np.square(standardized), axis=1)
    block_energy = np.convolve(energy, np.ones(config.block_length) / config.block_length, mode="valid")
    low, high = np.quantile(block_energy, [1.0 / 3.0, 2.0 / 3.0])
    if config.regime == "low_vol":
        keep = block_energy <= low
    elif config.regime == "high_vol":
        keep = block_energy >= high
    else:
        keep = (block_energy > low) & (block_energy < high)
    selected = candidates[keep]
    if not len(selected):
        raise ValueError("No calibration blocks match the selected volatility regime; try another regime.")
    return selected


def _portfolio_equity(returns: np.ndarray, weights: np.ndarray, config: ScenarioConfig) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gross = np.exp(returns) @ weights
        equity = np.column_stack([np.ones(len(returns)), np.cumprod(gross, axis=1)])
    equity[:, -1] *= 1.0 - config.liquidation_bps / (10_000.0 * config.liquidity_fraction)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        asset_terminal = np.exp(returns.sum(axis=1))
    if not np.isfinite(equity).all() or not np.isfinite(asset_terminal).all() or np.any(equity <= 0.0):
        raise ValueError("Scenario exceeds supported numerical range; reduce horizon or stress controls.")
    return equity


def _normalise_weights(weights: np.ndarray | list[float] | None, n_assets: int) -> np.ndarray:
    if weights is None:
        return np.full(n_assets, 1.0 / n_assets)
    array = np.asarray(weights, dtype=float)
    if array.shape != (n_assets,) or not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError("Provide one finite, non-negative weight per asset.")
    total = array.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Weights must have a positive finite sum.")
    return array / total


def _drawdowns(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity, axis=1)
    return np.max(1.0 - equity / peak, axis=1)


def _quantile_dict(values: np.ndarray, axis: int | None = None) -> dict[str, Any]:
    quantiles = np.quantile(values, _QUANTILES, axis=axis)
    return {f"p{round(q * 100):02d}": value.tolist() for q, value in zip(_QUANTILES, quantiles, strict=True)}


def _validate_int(name: str, value: int, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")


def _validate_number(name: str, value: float, minimum: float, maximum: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}.")
