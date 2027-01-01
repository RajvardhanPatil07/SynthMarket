# SynthMarket

[![CI](https://github.com/RajvardhanPatil07/SynthMarket/actions/workflows/ci.yml/badge.svg)](https://github.com/RajvardhanPatil07/SynthMarket/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/RajvardhanPatil07/SynthMarket)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Synthetic market histories for strategy research, robustness testing, and backtest stress scenarios.

SynthMarket is a local-first Python library and optional API/browser service for generating statistically plausible synthetic OHLCV market data. Its recurrent WGAN-GP and optional neural adapters can be evaluated against six built-in statistical models using a chronological held-out protocol. The project includes reproducible manifests, leakage-safe temporal validation, tail-risk and regime diagnostics, structural OHLCV validation, a CLI, benchmark helpers, and an optional FastAPI service.

> **Research software, not financial advice.** Synthetic data must not replace real out-of-sample validation and generated paths are not historical truth.

## What’s new in v0.4: Quant Validation & Risk Lab

- **Blind Model Arena:** rolling validation ranks candidate generators; a separate final evaluation reports only the selected candidate. The stateless guard checks the selection configuration, but cannot enforce a globally sealed test across repeated requests.
- **Data Quality:** checks raw CSV schema before pandas parsing, detects duplicates, ambiguous OHLCV and gaps in an explicit civil schedule, and reports point-in-time evidence limitations.
- **Portfolio Risk:** weighted joint stress scenarios, fee-aware rebalancing, concentration and reconciled expected-shortfall contributions.
- **Dynamic Risk:** training-only DCC covariance and matched constant-correlation comparison, descriptive holdout coverage and empirical shock replay.
- **Factor Lab:** predeclared causal signals, costs, validation-only selection and a separate held-out test; exploratory multiple-testing and overfitting diagnostics.
- **Market Replay:** independent scalar reference ledger reconciliation, isolated fixtures for external engines and explicit engine status.
- **Foundation Arena:** real statistical distribution scores; external model wrappers remain local and require pinned, licensed weights and cutoff evidence.
- **Experiment Library:** browser-local opt-in report snapshots, JSON import/export and comparison; a checksummed immutable local filesystem store is available through Python.

All newly hosted tools are bounded CPU computations. The three-asset portfolio demo and market demo are simulated fixtures, not evidence of real-market prediction. See [validation workflow](docs/blind-benchmark.md), [data and experiments](docs/data-and-experiments-v04.md), [portfolio risk](docs/portfolio-risk-v04.md), [dynamic scenarios](docs/dynamic-scenarios.md), [factor lab](docs/factor-lab.md), [market replay](docs/market-replay-v04.md), and [foundation arena](docs/foundation-arena.md).

## What's new in v0.3

- Registered `block-bootstrap` and `garch` statistical baselines.
- Added a `synthmarket` CLI for model listing, generation, evaluation, splitting, and validation.
- Added structural OHLCV validation with detailed violation counts.
- Added `POST /generate` to the optional API.
- Corrected the WGAN-GP schedule to run `n_critic` critic updates per generator update on fresh minibatches.
- Added separate generator/critic learning rates and deterministic training mode.
- Made checkpoint loading try PyTorch's safe `weights_only=True` mode first.
- Added baseline, persistence, determinism, no-leakage, CLI, and API tests.
- Added coverage, type checking, release notes, contribution guidance, and citation metadata.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

For the lightweight API and hosted research UI (without PyTorch):

```bash
python -m pip install -e ".[api]"
uvicorn synthmarket.api:app --host 127.0.0.1 --port 8000
```

For the local WGAN dashboard: `python -m pip install -e ".[neural]"` then `synthmarket-web`.

For everything: `python -m pip install -e ".[all]"`.

## CLI

```bash
synthmarket models
synthmarket validate --csv prices.csv
synthmarket split --csv prices.csv --validation 0.15 --test 0.15
synthmarket evaluate --csv prices.csv --close-column Close
synthmarket generate --csv prices.csv --model block-bootstrap \
  --paths 25 --length 252 --seed 42 --output synthetic.csv
```

Every subcommand prints JSON, making it easy to use from notebooks and shell pipelines.

## Python quickstart

```python
from synthmarket import build_manifest, chronological_split, regime_report, validate_ohlcv

validate_ohlcv(ohlcv, raise_on_error=True)
manifest = build_manifest(
    ohlcv,
    dataset_id="SPY_DAILY",
    version="2026.08.19",
    source="your-provider",
)
split = chronological_split(ohlcv, validation_fraction=0.15, test_fraction=0.15)
print(manifest.to_json())
print(split.sizes)
print(regime_report(split.test["Close"]))
```

## Statistical baseline benchmark

Run the deterministic benchmark before claiming that a neural model improves fidelity:

```bash
python examples/benchmark_baselines.py
python examples/benchmark_baselines.py --csv prices.csv
```

The example now reports path-wise fidelity, held-out tail risk, regime behavior, correlation, memorization diagnostics, seed uncertainty and predictive utility. The default fixture is simulated, **not** a real-market benchmark. Supply a dated price CSV for a real-data comparison.

## Quant Research Lab

Start the stateless CPU workspace locally:

```bash
python -m pip install -e ".[api]"
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the Atlas research workspaces. The original four are retained and extended with the tools above:

- **Model Arena:** common chronological train/validation/test partitions, fixed training-only regime thresholds, path-aware diagnostics, two seeds and real-only/synthetic-only/combined predictive utility on real holdout.
- **Scenario Studio:** hypothetical crash, volatility, co-movement and liquidity controls; equity fan and finite-grid reverse stress search.
- **Strategy Stress Test:** next-open fills, fee/spread/slippage, prior-volume participation, partial fills, cash/holdings ledger, forward tests, parameter sensitivity and synthetic path robustness.
- **Experiment Reports:** dataset fingerprints, effective parameters, seed, dependency metadata, downloadable JSON, opt-in device-local saving and side-by-side comparison. No server-side persistence in hosted mode.

Upload a CSV with an ascending unique `Date` column, 160–2,000 rows and up to six aligned asset close columns (positive and finite). For execution provide `Date,Open,High,Low,Close,Volume`. The built-in demo is simulated. See [Vercel deployment](docs/vercel.md) and [data catalog](docs/research-data.md).

## Model backends

- **Block / stationary bootstrap:** jointly resample historical features while preserving within-block dependence.
- **Gaussian GARCH:** separate marginals; no cross-asset dependence guarantee.
- **Correlated Student-t and GJR-GARCH:** heavy-tailed joint innovations, volatility persistence and asymmetric shocks (GJR).
- **Regime switching:** training-derived empirical Markov states and joint residuals.
- **WGAN-GP:** recurrent local neural generator, common fitted model checkpoint contract.
- **Conditional diffusion:** compact trainable DDPM, fixed horizon and low/normal/high volatility conditioning. This is an original small baseline, not a reproduction of the published Diffusion-TS model.
- **Kronos:** optional adapter for a caller-provided pinned official predictor. Requires verified pretraining cutoff no later than training end and strictly earlier than held-out start; individual draws are retained. No pretrained weights are bundled.

Neural training is opt-in via `pip install -e ".[neural]"` (or `.[dev]`). Read [research workflow notes](docs/quant-research.md) for local examples, adapter assumptions and validation limitations.

## Evaluation protocol

1. Record the exact dataset manifest and fingerprint.
2. Split chronologically into train, validation, and test periods.
3. Fit scalers and models on training data only.
4. Tune with train/validation periods only.
5. Generate without reading the held-out test period.
6. Compare distributional, temporal, dependence, tail-risk, and memorization metrics.
7. Evaluate strategy utility on unseen real data.
8. Repeat stochastic models across seeds and report uncertainty.
9. Store the experiment manifest and Git SHA with every result.

## API and deployment

The optional FastAPI service exposes `GET /health`, `GET /models`, and `POST /generate`. Start the included container with `docker compose up --build`. A production deployment should add authentication/RBAC, durable queues, object storage, rate limits, structured logging, metrics, tracing, and persistent experiment storage.

## Development

```bash
ruff check . --no-cache
mypy synthmarket
python -m pytest -p no:cacheprovider --cov=synthmarket
python -m compileall synthmarket tests examples
```

CI runs linting, tests with coverage, and compilation on Python 3.10, 3.11, and 3.12, plus dependency auditing. See `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/PRODUCTION.md`, `docs/MODEL_CARD_WGAN_GP.md`, and `docs/DATA_CARD.md`.

## Data, disclaimer, and license

The repository does not redistribute proprietary market datasets. Users are responsible for provider terms. SynthMarket is research software—not financial advice, an investment recommendation, or a production trading engine.

MIT License. See `LICENSE`.
