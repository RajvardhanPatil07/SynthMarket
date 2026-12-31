"""Walk-forward strategy selection and diagnostics for strategy overfitting.

These are research diagnostics, not investment recommendations or guarantees.
Sharpe probability formulas use per-period excess returns and assume IID
observations. Serial correlation, changing regimes and dependent trials can
make the reported probabilities optimistic.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from ..execution import ExecutionConfig, run_execution_backtest
from ..strategies import StrategySpec

_EULER_GAMMA = 0.5772156649015329


def _returns(values: Iterable[float]) -> np.ndarray:
    returns = np.asarray(list(values), dtype=float)
    if returns.ndim != 1 or not np.all(np.isfinite(returns)):
        raise ValueError("returns must be a one-dimensional collection of finite per-period excess returns.")
    return returns


def _period_sharpe(returns: np.ndarray) -> float | None:
    if len(returns) < 2:
        return None
    volatility = float(returns.std(ddof=1))
    if volatility <= 1e-12:
        return None
    return float(returns.mean() / volatility)


def probabilistic_sharpe(
    returns: Iterable[float],
    benchmark_sharpe: float = 0.0,
) -> float | None:
    """Estimate PSR using non-annualized excess returns and benchmark Sharpe.

    Returns None for too few observations, undefined variance or an invalid
    sampling-variance approximation, rather than a misleading zero/one.
    """
    values = _returns(returns)
    if not np.isfinite(benchmark_sharpe):
        raise ValueError("benchmark_sharpe must be finite.")
    ratio = _period_sharpe(values)
    if len(values) < 4 or ratio is None:
        return None
    sample_skew = float(skew(values, bias=False))
    sample_kurtosis = float(kurtosis(values, fisher=False, bias=False))
    variance = 1 - sample_skew * ratio + (sample_kurtosis - 1) * ratio**2 / 4
    if not np.isfinite(variance) or variance <= 0:
        return None
    return float(norm.cdf((ratio - benchmark_sharpe) * np.sqrt(len(values) - 1) / np.sqrt(variance)))


def deflated_sharpe(
    returns: Iterable[float],
    trial_sharpes: Iterable[float],
    *,
    effective_trials: int | None = None,
) -> dict[str, float | int | None]:
    """Deflate Sharpe against expected maximum under a zero-mean trial null.

    `trial_sharpes` are all attempted, unannualized Sharpe ratios, including
    discarded alternatives. Effective independent trial count may be supplied
    when justified; otherwise all trials are treated as independent.
    """
    values = _returns(returns)
    trials = _returns(trial_sharpes)
    if len(trials) == 0:
        raise ValueError("trial_sharpes must include at least one attempted trial.")
    n = len(trials) if effective_trials is None else effective_trials
    if not isinstance(n, int) or not 1 <= n <= len(trials):
        raise ValueError("effective_trials must be an integer from one to the number of trials.")
    trial_std = float(trials.std(ddof=1)) if len(trials) > 1 else 0.0
    threshold = 0.0
    if n > 1:
        threshold = trial_std * (
            (1 - _EULER_GAMMA) * norm.ppf(1 - 1 / n)
            + _EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))
        )
    return {
        "probability": probabilistic_sharpe(values, float(threshold)),
        "benchmark_period_sharpe": float(threshold),
        "observed_period_sharpe": _period_sharpe(values),
        "trial_count": len(trials),
        "effective_trials": n,
        "trial_sharpe_std": trial_std,
    }


def _one_history(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(ohlcv, pd.DataFrame) or ohlcv.empty:
        raise ValueError("ohlcv must be a non-empty DataFrame.")
    if isinstance(ohlcv.index, pd.MultiIndex):
        raise ValueError("strategy selection requires one chronological asset history, not concatenated paths.")
    if ohlcv.index.has_duplicates:
        raise ValueError("historical timestamps must be unique.")
    return ohlcv.sort_index()


def _candidate_run(
    ohlcv: pd.DataFrame, candidate: StrategySpec, config: ExecutionConfig
) -> tuple[dict[str, float], np.ndarray]:
    report = run_execution_backtest(ohlcv, candidate, config)
    return (
        {key: float(value) for key, value in report.per_path.iloc[0].items()},
        report.equity_curves["portfolio_return"].to_numpy(dtype=float)[1:],
    )


def parameter_sensitivity(
    ohlcv: pd.DataFrame,
    candidates: Sequence[StrategySpec],
    config: ExecutionConfig | None = None,
) -> dict[str, Any]:
    """Evaluate an explicit parameter grid on one history, retaining all trials.

    This is descriptive in-sample sensitivity, not out-of-sample validation.
    """
    history = _one_history(ohlcv)
    config = config or ExecutionConfig()
    if not candidates:
        raise ValueError("at least one strategy candidate is required.")
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        metrics, returns = _candidate_run(history, candidate, config)
        rows.append({
            "candidate_id": index,
            "strategy": candidate.to_dict(),
            "metrics": metrics,
            "period_sharpe": _period_sharpe(returns),
            "probabilistic_sharpe": probabilistic_sharpe(returns),
        })
    sharpes = np.asarray([row["metrics"]["sharpe"] for row in rows])
    return {
        "candidates": rows,
        "trial_count": len(rows),
        "median_sharpe": float(np.median(sharpes)),
        "sharpe_p05": float(np.quantile(sharpes, 0.05)),
        "sharpe_p95": float(np.quantile(sharpes, 0.95)),
        "best_candidate_id": int(np.argmax(sharpes)),
        "scope": "in-sample sensitivity only; use walk-forward for out-of-sample testing",
    }


def walk_forward_test(
    ohlcv: pd.DataFrame,
    candidates: Sequence[StrategySpec],
    train_size: int,
    test_size: int,
    config: ExecutionConfig | None = None,
) -> dict[str, Any]:
    """Select candidates on rolling train folds; evaluate only next unseen bars.

    Test windows are non-overlapping. The prior train bars warm up indicators,
    but each test fold starts with fresh cash and no outstanding positions.
    Fold-return compounding is an experiment summary, not a continuous live
    execution ledger (it excludes costs of liquidating at fold boundaries).
    """
    history = _one_history(ohlcv)
    config = config or ExecutionConfig()
    if train_size < 4 or test_size < 2:
        raise ValueError("train_size must be >=4 and test_size >=2.")
    if train_size + test_size > len(history):
        raise ValueError("history is too short for one complete train/test fold.")
    if not candidates:
        raise ValueError("at least one strategy candidate is required.")
    folds: list[dict[str, Any]] = []
    out_returns: list[float] = []
    for train_start in range(0, len(history) - train_size - test_size + 1, test_size):
        boundary = train_start + train_size
        end = boundary + test_size
        train = history.iloc[train_start:boundary]
        prefix = history.iloc[train_start:end]
        trials = [_candidate_run(train, candidate, config) for candidate in candidates]
        # The entire candidate grid is evaluated before any test data is used.
        scores = [row["sharpe"] for row, _ in trials]
        winner = int(np.argmax(scores))
        train_metrics, train_returns = trials[winner]
        # Undefined/constant-return Sharpe is recorded as zero for the null
        # trial distribution, matching the ledger's ranking convention.
        trial_sharpes = [_period_sharpe(returns) or 0.0 for _, returns in trials]
        report = run_execution_backtest(prefix, candidates[winner], config, start_at=history.index[boundary])
        test_returns = report.equity_curves["portfolio_return"].to_numpy(dtype=float)
        out_returns.extend(test_returns.tolist())
        folds.append({
            "train_start": str(train.index[0]),
            "train_end": str(train.index[-1]),
            "test_start": str(history.index[boundary]),
            "test_end": str(history.index[end - 1]),
            "selected_id": winner,
            "selected": candidates[winner].to_dict(),
            "train_metrics": train_metrics,
            "train_deflated_sharpe": deflated_sharpe(train_returns, trial_sharpes),
            "trial_train_sharpes": scores,
            "test_metrics": {key: float(value) for key, value in report.per_path.iloc[0].items()},
            "test_probabilistic_sharpe": probabilistic_sharpe(test_returns),
        })
    combined = np.asarray(out_returns)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + combined)))
    ratio = _period_sharpe(combined)
    return {
        "folds": folds,
        "fold_count": len(folds),
        "out_of_sample_bars": len(combined),
        "out_of_sample_returns": combined.tolist(),
        "aggregate": {
            "total_return": float(equity[-1] - 1),
            "sharpe": None if ratio is None else float(ratio * np.sqrt(config.periods_per_year)),
            "probabilistic_sharpe": probabilistic_sharpe(combined),
            "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
            "positive_fold_fraction": float(np.mean([fold["test_metrics"]["total_return"] > 0 for fold in folds])),
        },
        "assumptions": [
            "candidate selection uses train folds only",
            "test folds are chronological and non-overlapping",
            "test folds start flat; no boundary liquidation costs are included",
            "Sharpe probabilities assume IID excess returns and independent trials",
            "reserve a separate final holdout if using these results to revise the strategy grid",
        ],
    }


def path_robustness(model_results: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, float | int]]:
    """Summarize strategy outcomes across separate simulated model/path bundles.

    A path contributes one observation. No return-series concatenation or
    independence between model draws is assumed; no probabilistic inference
    about future actual markets is claimed.
    """
    if not model_results:
        raise ValueError("at least one model result is required.")
    output: dict[str, dict[str, float | int]] = {}
    for name, frame in model_results.items():
        required = ["total_return", "max_drawdown", "sharpe"]
        if not isinstance(frame, pd.DataFrame) or frame.empty or not set(required).issubset(frame.columns):
            raise ValueError(f"{name}: per-path results must include {required}.")
        if frame.index.has_duplicates:
            raise ValueError(f"{name}: each path must have a unique result.")
        values = frame[required].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: per-path metrics must be finite.")
        returns, drawdowns, sharpes = values.T
        output[name] = {
            "path_count": len(returns),
            "median_return": float(np.median(returns)),
            "return_p05": float(np.quantile(returns, 0.05)),
            "return_p95": float(np.quantile(returns, 0.95)),
            "worst_drawdown": float(np.min(drawdowns)),
            "drawdown_p05": float(np.quantile(drawdowns, 0.05)),
            "median_sharpe": float(np.median(sharpes)),
            "profitable_fraction": float(np.mean(returns > 0)),
        }
    return output
