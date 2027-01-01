"""Bounded, stateless research operations shared by the local and hosted workspaces."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
import pandas as pd

STATISTICAL_MODELS = (
    "block-bootstrap", "stationary-bootstrap", "garch",
    "student-t-garch", "gjr-garch", "regime-switching",
)
MAX_ROWS = 2000
MAX_ASSETS = 6
MAX_CSV_BYTES = 512_000


def _integer(value: Any, name: str, low: int, high: int) -> int:
    try:
        result = int(value)
        if float(value) != result or not low <= result <= high:
            raise ValueError()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer between {low} and {high}.") from exc
    return result


def _number(value: Any, name: str, low: float, high: float) -> float:
    try:
        result = float(value)
        if not low <= result <= high:
            raise ValueError()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be between {low} and {high}.") from exc
    return result


def sample_market() -> pd.DataFrame:
    """An explicitly simulated, deterministic OHLCV fixture (not market data)."""
    rng = np.random.default_rng(2027)
    n = 420
    sigma = np.where(np.arange(n) % 100 < 25, .025, .009)
    close = 100 * np.exp(np.cumsum(rng.normal(.0003, sigma)))
    opens = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, .002, n))
    return pd.DataFrame({
        "Open": opens,
        "High": np.maximum(opens, close) * 1.003,
        "Low": np.minimum(opens, close) * .997,
        "Close": close,
        "Volume": rng.integers(20_000, 120_000, n),
    }, index=pd.bdate_range("2020-01-01", periods=n, name="Date"))


def fixture_preview() -> list[tuple[str, float]]:
    """Expose exactly the demo close series, rebased to its first observation."""
    close = sample_market()["Close"]
    first = float(close.iloc[0])
    return [(date.date().isoformat(), float(value) / first * 100) for date, value in close.items()]


def read_research_data(csv_text: str | None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Accept dated aligned closes or actual single-asset OHLCV without silently filling data."""
    if csv_text is None or not csv_text.strip():
        frame = sample_market()
        return frame, frame[["Close"]], "simulated demo fixture (not historical market data)"
    if len(csv_text.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the 512 KB workspace limit.")
    frame = pd.read_csv(io.StringIO(csv_text), nrows=MAX_ROWS + 1)
    if not 160 <= len(frame) <= MAX_ROWS or not 2 <= len(frame.columns) <= MAX_ASSETS + 1:
        raise ValueError("Provide 160–2000 dated observations and at most six numeric columns.")
    first = str(frame.columns[0])
    if first.lower() not in {"date", "timestamp", "datetime"}:
        raise ValueError("First CSV column must be Date, Timestamp, or Datetime.")
    index = pd.to_datetime(frame.pop(first), errors="raise", utc=True)
    if index.isna().any() or not index.is_monotonic_increasing or index.duplicated().any():
        raise ValueError("Dates must be unique and strictly increasing.")
    frame.index = pd.DatetimeIndex(index, name="Date")
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.has_duplicates or any(not c for c in frame.columns):
        raise ValueError("Column names must be unique and nonempty.")
    frame = frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("All observations must be finite; align observations before upload.")
    names = {c.lower(): c for c in frame.columns}
    if {"open", "high", "low", "close", "volume"} <= names.keys():
        frame = frame.rename(columns={names[c]: c.title() for c in ("open", "high", "low", "close", "volume")})
        frame = frame[["Open", "High", "Low", "Close", "Volume"]]
        if ((frame[["Open", "High", "Low", "Close"]] <= 0).any().any()
                or (frame.Volume < 0).any()
                or (frame.High < frame[["Open", "Low", "Close"]].max(axis=1)).any()
                or (frame.Low > frame[["Open", "High", "Close"]].min(axis=1)).any()):
            raise ValueError("OHLCV must be positive prices, nonnegative volume and consistent bars.")
        return frame, frame[["Close"]], "user-supplied OHLCV; provenance not independently verified"
    if any(c in names for c in ("open", "high", "low", "volume")):
        raise ValueError("For OHLCV supply all five fields; otherwise use aligned asset close columns only.")
    if (frame <= 0).any().any():
        raise ValueError("Close prices must be strictly positive.")
    return frame, frame, "user-supplied aligned closes; provenance not independently verified"


def json_ready(value: Any) -> Any:
    """Return strict JSON values without serializing non-finite numbers."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_research(tool: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a bounded request without durable server state, market calls or arbitrary code."""
    from .data.versioning import build_manifest, dataframe_fingerprint
    from .experiments.manifest import ExperimentManifest

    csv_text = payload.get("csv")
    if csv_text is not None and not isinstance(csv_text, str):
        raise ValueError("csv must contain text.")
    frame, closes, source = read_research_data(csv_text)
    seed = _integer(payload.get("seed", 42), "seed", 0, 2**32 - 2)
    params: dict[str, Any] = {}
    fingerprint = dataframe_fingerprint(frame)
    dataset = build_manifest(frame, dataset_id="workspace-input", version=fingerprint[:16], source=source)
    if tool == "benchmark":
        from .benchmark import run_research_benchmark

        names = payload.get("models", ["block-bootstrap", "student-t-garch", "stationary-bootstrap"])
        if (not isinstance(names, list) or not 1 <= len(names) <= 4
                or any(not isinstance(name, str) or name not in STATISTICAL_MODELS for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("Choose one to four distinct hosted statistical models.")
        n_paths = _integer(payload.get("n_paths", 12), "n_paths", 2, 30)
        horizon = min(30, int(len(closes) * .15) - 2)
        result = run_research_benchmark(
            closes, names, seeds=(seed, seed + 1), n_paths=n_paths, horizon=horizon,
        )
        params = {"models": names, "seeds": [seed, seed + 1], "n_paths": n_paths,
                  "horizon": horizon, "split": result["split"]}
    elif tool in {"scenario", "reverse"}:
        from .scenarios import ScenarioConfig, generate_scenarios, reverse_stress_test

        config = ScenarioConfig(
            horizon=_integer(payload.get("horizon", 30), "horizon", 5, 120),
            n_paths=_integer(payload.get("n_paths", 100), "n_paths", 10, 160),
            crash_fraction=_number(payload.get("crash_fraction", .20), "crash_fraction", 0, .8),
            volatility_multiplier=_number(payload.get("volatility_multiplier", 1.5), "volatility_multiplier", .25, 3),
            crisis_correlation=_number(payload.get("crisis_correlation", .5), "crisis_correlation", 0, 1),
            liquidity_fraction=_number(payload.get("liquidity_fraction", .5), "liquidity_fraction", .05, 1),
            regime=str(payload.get("regime", "all")),
            seed=seed,
        )
        from dataclasses import asdict

        params = asdict(config)
        returns = np.diff(np.log(closes.to_numpy()), axis=0)
        if tool == "scenario":
            result = generate_scenarios(returns, config).to_dict()
        else:
            params["target_drawdown"] = _number(payload.get("target_drawdown", .20), "target_drawdown", .01, .9)
            params["breach_probability"] = _number(payload.get("breach_probability", .5), "breach_probability", .05, 1)
            params.update(max_crash_fraction=.8, grid_points=21)
            result = reverse_stress_test(
                returns, config, target_drawdown=params["target_drawdown"],
                breach_probability=params["breach_probability"], max_crash_fraction=.8, grid_points=21,
            )
    elif tool == "execution":
        from .data_utils import features_to_ohlcv, ohlcv_to_features
        from .evaluation.robustness import parameter_sensitivity, path_robustness, walk_forward_test
        from .execution import ExecutionConfig, run_execution_backtest
        from .models.registry import get_model
        from .strategies import make_strategy_spec
        from .validation.ohlc import validate_ohlcv

        if not {"Open", "High", "Low", "Close", "Volume"} <= set(frame.columns):
            raise ValueError("Execution requires actual Open, High, Low, Close and Volume fields.")
        execution_config = ExecutionConfig(
            fee_bps=_number(payload.get("fee_bps", 1), "fee_bps", 0, 100),
            spread_bps=_number(payload.get("spread_bps", 2), "spread_bps", 0, 200),
            slippage_bps=_number(payload.get("slippage_bps", 2), "slippage_bps", 0, 200),
            max_participation=_number(payload.get("max_participation", .1), "max_participation", .001, 1),
        )
        candidates = [
            make_strategy_spec("sma_crossover", {"short_window": s, "long_window": lg})
            for s, lg in ((5, 20), (10, 30), (20, 50))
        ]
        split = int(.75 * len(frame))
        train_size, test_size = max(100, len(frame) // 2), max(25, len(frame) // 5)
        params = {"config": execution_config.to_dict(), "candidates": [s.to_dict() for s in candidates],
                  "heldout_start": str(frame.index[split]), "train_size": train_size, "test_size": test_size}
        # Strategy candidate selection happens within chronological walk-forward folds.
        report = run_execution_backtest(
            frame, strategy=candidates[1], config=execution_config, start_at=frame.index[split],
        )
        training = frame.iloc[:split]
        features = ohlcv_to_features(training).to_numpy()
        # Fit only pre-holdout OHLCV feature vectors. Keep each generated path independent.
        stress_models = ("block-bootstrap", "stationary-bootstrap")
        stress_paths, stress_horizon = 8, 80
        stress_metrics = {}
        for name in stress_models:
            model = get_model(name, seed=seed).fit(features)
            generated = model.generate(stress_paths, stress_horizon, seed=seed)
            paths = []
            for path in generated:
                bars = features_to_ohlcv(
                    path, float(training.Close.iloc[-1]), float(training.Volume.iloc[-1]),
                    index=pd.bdate_range("2000-01-03", periods=stress_horizon, name="date"),
                )
                validate_ohlcv(bars, raise_on_error=True)
                paths.append(bars)
            panel = pd.concat(paths, keys=range(stress_paths), names=["path_id", "date"])
            stress_metrics[name] = run_execution_backtest(
                panel, strategy=candidates[1], config=execution_config,
            ).per_path
        params.update(stress_models=list(stress_models), stress_paths=stress_paths, stress_horizon=stress_horizon)
        result = {
            "heldout_fixed_strategy": report.to_dict(),
            "synthetic_execution_robustness": path_robustness(stress_metrics),
            "synthetic_execution_assumptions": (
                "Training-only joint OHLCV returns bootstrapped into independent synthetic paths. "
                "Synthetic volumes and fills are hypothetical, not predictions of real liquidity."
            ),
            "walk_forward": walk_forward_test(frame, candidates, train_size=train_size,
                                             test_size=test_size, config=execution_config),
            "training_parameter_sensitivity": parameter_sensitivity(
                frame.iloc[:split], candidates, config=execution_config,
            ),
            "heldout_start": str(frame.index[split]),
        }
    else:
        raise ValueError("Unknown research tool.")
    manifest = ExperimentManifest.from_dataset(dataset, model=tool, seed=seed, parameters=params)
    return json_ready({"tool": tool, "source": source, "dataset": dataset.to_dict(),
                       "experiment": manifest.to_dict(), "result": result,
                       "input_sha256": hashlib.sha256((csv_text or "simulated-v1").encode()).hexdigest()})
