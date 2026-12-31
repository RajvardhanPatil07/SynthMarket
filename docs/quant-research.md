# Research workflow and model limitations

## Reproducible local benchmark

```python
import pandas as pd
from synthmarket.benchmark import run_research_benchmark

prices = pd.read_csv("aligned_closes.csv", index_col=0, parse_dates=True)
report = run_research_benchmark(
    prices, ["block-bootstrap", "stationary-bootstrap", "student-t-garch", "gjr-garch", "regime-switching"],
    seeds=(7, 8, 9), n_paths=30, horizon=30,
)
```

Choose models/parameters using validation only. Reserve the untouched real test partition for final comparisons. Empirical uncertainty across model seeds/paths is descriptive; it is not an independent confidence interval about future market outcomes. No real market outperformance is claimed.

## Local neural adapters

Install `synthmarket[neural]`. Fit WGAN or conditional diffusion to chronological *training* returns only. Set diffusion sequence length equal to the generation horizon. Conditioning selects a learned training regime; it does not guarantee a realized volatility threshold.

```python
from synthmarket.models.registry import get_model

model = get_model("conditional-diffusion", sequence_length=30, epochs=20, diffusion_steps=30, seed=7)
model.fit(train_returns)  # (time, features), never data from validation/test
paths = model.generate(20, 30, condition="high", seed=7)
model.save("artifacts/diffusion.pt")
```

Kronos is an optional, dependency-injected adapter. Supply an official predictor with pinned model identity, weights revision, verified pretraining cutoff and dated OHLCV training context. The adapter refuses unknown/overlapping holdout cutoffs, and requests one forecast draw at a time rather than averaging a sample bundle. Real external weights and GPU performance have not been benchmarked in this branch. See [Kronos repository](https://github.com/shiyu-coder/Kronos).

## Scenarios and execution

Scenario controls apply to hypothetical paths, not market forecasts. Reverse stress reports the first shock on a disclosed tested grid whose empirical drawdown breach fraction meets the target; it is not a global optimum or a probability forecast. The training-only bootstrap model stress test preserves joint feature vectors but reconstructed volumes are simulated.

The next-open execution model uses previous completed bar volume to cap fills. It tracks actual cash and shares, allowing fractional shares. Spread/slippage are explicit assumptions, not order-book observations. Walk-forward folds reset cash; report compounding excludes boundary liquidation. Probabilistic and deflated Sharpe diagnostics assume IID excess returns/independent trials; correlated candidates and serial dependence can invalidate nominal probabilities.

External engine helpers:

- `synthmarket.integrations.external.write_lean_daily_equity(frame, root, ticker)` exports one synthetic daily US equity path into an isolated LEAN data directory. Dates must be exchange session labels (naive midnight), prices are scaled to integer 1/10,000 dollars. The caller configures security master/factor files, market hours and backtest separately. Do not overwrite or combine with licensed real data.
- `synthmarket.integrations.external.to_nautilus_bars(frame, bar_type, instrument)` builds native NautilusTrader bars for an independently installed engine. Use explicit timezone-aware **bar close** timestamps and a caller-configured synthetic instrument. Set venue, fill model and strategy in that engine; this adapter does not run a live account.
- `synthmarket.data.providers.snapshot_openbb_equity(...)` uses an explicitly selected, authorized OpenBB provider and immutable catalog snapshot with user-specified data license/calendar/adjustment. Provider subscriptions/credentials and adjustment correctness are the caller's responsibility.

The LEAN file encoding and OpenBB adapter are fixture-tested; native Nautilus runtime and live external provider data were not tested here. No third-party code or weights are vendored.

Primary references: [LEAN data format](https://www.quantconnect.com/docs/v2/lean-engine/data-format/us-equity), [Nautilus bar semantics](https://nautilustrader.io/docs/latest/concepts/data/bar/), [OpenBB historical prices](https://docs.openbb.co/odp/python/reference/equity/price/historical/), [DCC motivation](https://www.nber.org/papers/w8554), [Deflated Sharpe](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
