"""Causal, predeclared factor experiments with a sealed final evaluation.

All strategies use completed close observations, an additional close-to-close
execution lag and non-overlapping holding periods. The simulated strategies
are illustrative research diagnostics, not an execution or prediction claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_1samp

from ..models.baselines import BlockBootstrapModel
from .utility import training_utility


@dataclass(frozen=True)
class FactorCandidate:
    id: str
    label: str
    family: str
    lookback: int

    @property
    def history(self) -> int:
        return self.lookback * (2 if self.family == "volatility" else 1)


CANDIDATES = (
    FactorCandidate("momentum-5", "Momentum · 5 bars", "momentum", 5),
    FactorCandidate("momentum-10", "Momentum · 10 bars", "momentum", 10),
    FactorCandidate("momentum-20", "Momentum · 20 bars", "momentum", 20),
    FactorCandidate("reversal-1", "Reversal · 1 bar", "reversal", 1),
    FactorCandidate("reversal-3", "Reversal · 3 bars", "reversal", 3),
    FactorCandidate("reversal-5", "Reversal · 5 bars", "reversal", 5),
    FactorCandidate("volatility-5", "Volatility contraction · 5 bars", "volatility", 5),
    FactorCandidate("volatility-10", "Volatility contraction · 10 bars", "volatility", 10),
)
_WARMUP = max(candidate.history for candidate in CANDIDATES)
_FDR_MIN_OBSERVATIONS = 8
_PBO_BLOCKS = 6
_PBO_MIN_PERIODS = 24


def _validated_prices(prices: pd.DataFrame) -> np.ndarray:
    if not isinstance(prices, pd.DataFrame) or not 160 <= len(prices) <= 20_000:
        raise ValueError("Factor Lab requires 160–20,000 chronological observations.")
    if not 1 <= prices.shape[1] <= 50 or prices.columns.has_duplicates:
        raise ValueError("Provide one to 50 uniquely named assets.")
    if isinstance(prices.index, pd.MultiIndex) or not prices.index.is_unique or prices.index.hasnans:
        raise ValueError("Factor Lab requires a unique, non-missing, single-level time index.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Prices must be ordered chronologically.")
    try:
        values = prices.to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("All prices must be numeric.") from exc
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Prices must be finite and strictly positive.")
    return np.log(values)


def _bounded_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    return int(value)


def _score(log_prices: np.ndarray, decision: int, candidate: FactorCandidate) -> np.ndarray:
    width = candidate.lookback
    recent = log_prices[decision - width : decision + 1]
    if candidate.family == "momentum":
        return recent[-1] - recent[0]
    if candidate.family == "reversal":
        return recent[0] - recent[-1]
    previous = log_prices[decision - 2 * width : decision - width + 1]
    return np.diff(previous, axis=0).std(axis=0) - np.diff(recent, axis=0).std(axis=0)


def _weights(scores: np.ndarray) -> np.ndarray:
    """Long-only top-half rule, splitting a marginal tied rank fairly."""
    count = len(scores)
    if count == 1:
        return np.array([float(scores[0] > 0)])
    slots = (count + 1) // 2
    cutoff = np.sort(scores)[-slots]
    above, at = scores > cutoff, scores == cutoff
    result = above.astype(float) / slots
    result[at] = (slots - int(above.sum())) / (slots * int(at.sum()))
    return result


def _rank_corr(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    value = float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])
    return float(np.clip(value, -1.0, 1.0)) if np.isfinite(value) else None


def _ic(scores: np.ndarray, targets: np.ndarray) -> tuple[float | None, int, float | None]:
    """Date-level rank IC for multi-asset data; time-series Spearman otherwise."""
    if scores.shape[1] == 1:
        value = _rank_corr(scores[:, 0], targets[:, 0])
        count = len(scores) if value is not None else 0
        p_value = None
        if value is not None and count >= _FDR_MIN_OBSERVATIONS:
            p = float(spearmanr(scores[:, 0], targets[:, 0]).pvalue)
            p_value = p if np.isfinite(p) else None
        return value, count, p_value

    values = [
        value
        for row, target in zip(scores, targets, strict=True)
        if (value := _rank_corr(row, target)) is not None
    ]
    count = len(values)
    p_value = None
    # Constant IC and small samples cannot support the usual t approximation.
    if count >= _FDR_MIN_OBSERVATIONS and np.std(values, ddof=1) > 1e-12:
        p = float(ttest_1samp(values, 0.0).pvalue)
        p_value = p if np.isfinite(p) else None
    return (float(np.mean(values)) if values else None), count, p_value


def _segment(
    log_prices: np.ndarray,
    start: int,
    end: int,
    candidate: FactorCandidate,
    horizon: int,
    fee_bps: float,
) -> tuple[dict[str, Any], np.ndarray]:
    # A target begins one completed close after the decision, and expires
    # strictly before the split boundary. Decision dates are non-overlapping
    # in target return time (the next entry equals the previous exit).
    decisions = range(max(start, _WARMUP), end - horizon - 1, horizon)
    scores, targets, returns, turnover = [], [], [], []
    current = np.zeros(log_prices.shape[1], dtype=float)
    for decision in decisions:
        score = _score(log_prices, decision, candidate)
        target_log = log_prices[decision + 1 + horizon] - log_prices[decision + 1]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            relatives = np.exp(target_log)
        if not np.isfinite(relatives).all() or np.any(relatives <= 0):
            raise ValueError("Holding-period price relatives exceed supported numerical range.")
        weight = _weights(score)
        traded = float(np.abs(weight - current).sum())
        fee_fraction = traded * fee_bps / 10_000
        cash = max(0.0, 1.0 - float(weight.sum()))
        gross = float(cash + weight @ relatives)
        net = (1.0 - fee_fraction) * gross
        if not np.isfinite(net) or net <= 0:
            raise ValueError("Portfolio growth exceeds supported numerical range.")
        scores.append(score)
        targets.append(target_log)
        returns.append(net - 1.0)
        turnover.append(traded)
        # Realistic pre-rebalance drift: holdings grow by their respective
        # relatives, cash remains cash, and fees reduce the portfolio NAV.
        current = weight * relatives / gross

    net_returns = np.asarray(returns)
    if len(net_returns) < 2:
        raise ValueError("Each chronological segment needs at least two complete holding periods.")
    ic, count, p_value = _ic(np.asarray(scores), np.asarray(targets))
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        equity = np.r_[1.0, np.cumprod(1.0 + net_returns)]
        drawdowns = 1.0 - equity / np.maximum.accumulate(equity)
    if not np.isfinite(equity).all() or np.any(equity <= 0) or not np.isfinite(drawdowns).all():
        raise ValueError("Compounded strategy wealth exceeds supported numerical range.")
    mean_net = float(np.sum(net_returns / net_returns.size))
    if not np.isfinite(mean_net):
        raise ValueError("Mean strategy return exceeds supported numerical range.")
    return {
        "n_periods": int(net_returns.size),
        "net_total_return": float(equity[-1] - 1.0),
        "mean_net_return": mean_net,
        "mean_turnover": float(np.mean(turnover)),
        "positive_period_fraction": float(np.mean(net_returns > 0.0)),
        "max_drawdown": float(drawdowns.max()),
        "information_coefficient": ic,
        "ic_observations": count,
        "ic_p_value": p_value,
    }, net_returns


def benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """BH adjusted p-values; untestable hypotheses retain their multiplicity."""
    if not p_values:
        return []
    values = np.asarray([1.0 if p is None else p for p in p_values], dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be finite probabilities, or None.")
    order = np.argsort(values, kind="stable")
    adjusted = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(values)
    result[order] = np.clip(adjusted, 0, 1)
    return [float(q) if p is not None else None for p, q in zip(p_values, result, strict=True)]


def _pbo(development_returns: np.ndarray) -> dict[str, Any]:
    """Exploratory CSCV below-median rate, never using final test periods."""
    count, candidates = development_returns.shape
    if count < _PBO_MIN_PERIODS or candidates < 4:
        return {
            "status": "insufficient_data",
            "value": None,
            "development_periods": count,
            "minimum_periods": _PBO_MIN_PERIODS,
            "note": "Need at least 24 non-overlapping development periods and four candidates.",
        }
    if np.all(development_returns == development_returns[:, :1]):
        return {
            "status": "indistinguishable_candidates",
            "value": None,
            "development_periods": count,
            "note": "All candidate outcomes are identical; a relative-rank diagnostic is not meaningful.",
        }
    size = count // _PBO_BLOCKS
    # Equal contiguous blocks; discard the incomplete trailing block remainder.
    blocks = np.arange(size * _PBO_BLOCKS).reshape(_PBO_BLOCKS, size)
    failures, selections = 0, 0
    for picked in combinations(range(_PBO_BLOCKS), _PBO_BLOCKS // 2):
        other = [i for i in range(_PBO_BLOCKS) if i not in picked]
        training_scores = (development_returns[blocks[list(picked)].ravel()] / (size * len(picked))).sum(axis=0)
        selected = int(np.argmax(training_scores))
        heldout_scores = (development_returns[blocks[other].ravel()] / (size * len(other))).sum(axis=0)
        ranks = rankdata(heldout_scores, method="average")
        percentile = float((ranks[selected] - 0.5) / candidates)
        failures += int(percentile <= 0.5)
        selections += 1
    return {
        "status": "exploratory",
        "value": failures / selections,
        "development_periods": count,
        "used_periods": size * _PBO_BLOCKS,
        "blocks": _PBO_BLOCKS,
        "partitions": selections,
        "note": (
            "Fraction of complementary development partitions whose selected candidate is at or below the "
            "median complementary score, using midranks. CSCV is not chronological validation; "
            "serial dependence and few regimes can distort it. Not an estimated chance of future loss."
        ),
    }


def _augmentation(train: np.ndarray, test: np.ndarray, seed: int) -> dict[str, Any]:
    """Fixed equal-example ridge diagnostic independent of factor selection."""
    real_train = np.diff(train, axis=0)
    real_test = np.diff(test, axis=0)
    generator = BlockBootstrapModel(block_length=5, seed=seed).fit(real_train)
    simulated = generator.generate(25, min(80, len(real_train)), seed=seed)
    return {
        "method": "train-only joint block bootstrap; equal-budget fixed next-return ridge learners",
        "metrics": training_utility(real_train, simulated, real_test, lag=5, seed=seed),
        "note": "Prediction utility on the same test window is not a trading result or a factor selection input.",
    }


def factor_lab(
    prices: pd.DataFrame,
    *,
    seed: int = 42,
    horizon: int = 5,
    fee_bps: float = 5,
) -> dict[str, Any]:
    """Evaluate the fixed family of eight candidates and test only the winner.

    The 60/20/20 split is defined on the time axis before evaluations; a
    decision at t uses closes up to t, executes at t+1 and exits at t+1+horizon.
    All labels stay in the originating split. A fixed training-only synthetic
    augmentation diagnostic is reported after the validation decision.
    """
    seed = _bounded_int(seed, "seed", 0, 2**32 - 1)
    horizon = _bounded_int(horizon, "horizon", 1, 10)
    if isinstance(fee_bps, (bool, np.bool_)):
        raise ValueError("fee_bps must be a finite value in [0, 500].")
    try:
        fee_bps = float(fee_bps)
    except (TypeError, ValueError) as exc:
        raise ValueError("fee_bps must be a finite value in [0, 500].") from exc
    if not np.isfinite(fee_bps) or not 0 <= fee_bps <= 500:
        raise ValueError("fee_bps must be a finite value in [0, 500].")

    log_prices = _validated_prices(prices)
    n = len(prices)
    a, b = int(n * 0.6), int(n * 0.8)
    candidate_rows: list[dict[str, Any]] = []
    development = []
    for candidate in CANDIDATES:
        train, train_returns = _segment(log_prices[:a], 0, a, candidate, horizon, fee_bps)
        validation, validation_returns = _segment(log_prices[:b], a, b, candidate, horizon, fee_bps)
        candidate_rows.append({
            "id": candidate.id,
            "label": candidate.label,
            "family": candidate.family,
            "lookback": candidate.lookback,
            "train": train,
            "validation": validation,
            "validation_p_value": validation["ic_p_value"],
        })
        development.append(np.concatenate((train_returns, validation_returns)))

    q_values = benjamini_hochberg([row["validation_p_value"] for row in candidate_rows])
    for row, q_value in zip(candidate_rows, q_values, strict=True):
        row["validation_q_value"] = q_value
        row["validation_fdr_10pct"] = q_value <= 0.1 if q_value is not None else None

    winner = max(range(len(candidate_rows)), key=lambda i: candidate_rows[i]["validation"]["mean_net_return"])
    selected = CANDIDATES[winner]
    # The final segment is evaluated exactly once for the selected strategy.
    test, _ = _segment(log_prices, b, n, selected, horizon, fee_bps)
    def split_record(start: int, end: int) -> dict[str, Any]:
        decisions = list(range(max(start, _WARMUP), end - horizon - 1, horizon))
        return {
            "start": str(prices.index[start]),
            "end": str(prices.index[end - 1]),
            "rows": end - start,
            "first_decision": str(prices.index[decisions[0]]),
            "first_entry": str(prices.index[decisions[0] + 1]),
            "last_exit": str(prices.index[decisions[-1] + horizon + 1]),
            "n_periods": len(decisions),
        }

    return {
        "status": "ok",
        "selected_candidate": selected.id,
        "selection_metric": "validation_mean_net_return",
        "candidates": candidate_rows,
        "final_test": {"candidate_id": selected.id, "metrics": test},
        "split": {
            "train": split_record(0, a),
            "validation": split_record(a, b),
            "test": split_record(b, n),
            "target_horizon": horizon,
            "execution_lag": 1,
            "common_warmup": _WARMUP,
        },
        "assets": [str(asset) for asset in prices.columns],
        "fee_bps": fee_bps,
        "seed": seed,
        "ic_kind": "mean cross-sectional Spearman rank IC" if prices.shape[1] > 1 else
        "single-asset time-series Spearman rank diagnostic (not cross-sectional IC)",
        "pbo": _pbo(np.stack(development, axis=1)),
        "augmentation_utility": _augmentation(log_prices[:a], log_prices[b:], seed),
        "assumptions": [
            "Fixed candidate universe: trailing momentum, short-term reversal and volatility contraction.",
            "Close-only simulation; observe t, execute t+1 close, hold for h bars. No overlapping target periods.",
            "Labels cannot cross split boundaries. All score history is causal; earlier closes may warm up a split.",
            "Multi-asset: equal-weight highest-ranked half, split tied ranks fairly; single asset: long if score > 0.",
            "Each split starts with cash. Charge one-way fees per traded notional, including first entry; "
            "weights drift between rebalances, cash earns zero, final positions are marked to market.",
            "Selection maximizes mean cost-adjusted validation period return; ties follow the declared order.",
            "Only the selected factor is evaluated on final test. Repeated research runs can compromise the holdout.",
            "IC p-values use non-overlapping targets but approximate tests still assume independence or weak "
            "dependence; BH adjustment includes all eight candidates. These are exploratory, not proven signals.",
            "CSCV is development-only and uses mean net returns, not an estimate of live profitability.",
            "All prices are caller-supplied; point-in-time provenance and tradability are not certified.",
        ],
    }
