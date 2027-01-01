# Portfolio Risk Lab

The lab stress-tests an explicitly supplied, long-only portfolio of aligned
close prices. It answers a research question: under a historical block-bootstrap
scenario and an additional hypothetical cumulative market shock, which holdings
and trading costs caused portfolio losses? It is **not** a trading recommendation,
forward risk forecast, independently verified market history, or real-market
probability estimate.

```python
import pandas as pd
from synthmarket.evaluation.portfolio_risk import portfolio_risk_report

prices = pd.read_csv("aligned_close_prices.csv", index_col="Date", parse_dates=True)
result = portfolio_risk_report(
    prices[["AssetA", "AssetB"]],
    weights={"AssetA": 0.9, "AssetB": 0.1},
    horizon=30,
    n_paths=100,
    confidence=0.95,
    rebalance_frequency="weekly",
    cost_bps=5,
    crash_fraction=0.20,
    seed=42,
)
print(result["portfolio"]["expected_shortfall"])
print(result["portfolio"]["es_components"])
```

## Data and portfolio contract

- Provide chronological, unique, aligned observations with finite positive
  prices, at least 11 prices (10 returns), and distinct string asset labels.
  Missing sessions, adjustments and vendor provenance must be investigated
  separately; the API never imputes data or silently adds/reweights an asset.
- Weight fractions must be finite, nonnegative, sum to one, and either map
  exactly to every asset name (including zeros) or follow column order. Omitted
  weights mean equal-weight. Percentage values such as 90 and 10 are rejected.
- All supplied rows constitute calibration. There is no held-out validation
  or pretraining-cutoff claim. The response prints the actual calibration
  boundaries, row count and eligible contiguous blocks; tests should provide a
  separate historical calibration period and must label synthetic data honestly.
- Simulation samples joint blocks of five consecutive return observations.
  A common cumulative shock is spread over the horizon as log drift; realized
  terminal losses will differ because the sampled history is still present.
  Both competing portfolio policies use exactly the same scenario draws.
- Equity starts at one, with a free initial allocation. Daily, weekly and
  monthly correspond to 1, 5 and 21 **input bars**; these are not asserted to be
  exchange-calendar weeks or months. Reallocation occurs at completed-bar
  closes but not after the last bar. `none` or `buy-and-hold` skips reallocation.
  No short positions, leverage, external capital flows, dividends, interest,
  terminal liquidation, liquidity or executable fill guarantees are modeled.

## Accounting and interpretation

A rebalance pays the requested basis-point rate on gross absolute traded
notional (both sells and buys). The implementation solves for self-financing
post-fee target holdings: if pre-trade holdings are \(h\), NAV is \(V\),
target weights are \(w\), and fee rate is \(c\), the new invested NAV \(X\)
satisfies

```
X = V - c * sum(abs(X * w - h))
```

Turnover is accumulated gross traded notional divided by contemporaneous
pre-trade equity at each rebalance, and mean cost is NAV units as a fraction of
the initial one. The zero-fee buy-and-hold comparator starts with the same
weights and is marked to market on the same paths.

VaR and Expected Shortfall (ES) are signed terminal horizon loss fractions:
a negative loss represents a gain. VaR uses the inverse empirical CDF of loss.
ES averages exactly the worst `(1-confidence)*n_paths` tail mass; a fractional
cutoff is shared among tied losses rather than resolved by arbitrary index
order. A tiny tail mass is descriptive and unstable. Read `tail_mass` and
`tail_scenarios`; increasing simulated draw count cannot cure inadequate
historical coverage.

Realized loss contributions are averaged across exactly the same tail used for
portfolio ES. Their sum plus the cost component equals ES, subject only to
floating-point error. A negative asset contribution offsets other losses.
These are additive realized P&L contributions, not marginal derivatives of
the dynamically rebalanced strategy. The buy-and-hold loss is linear in
initial weights; for that comparator only, the report also exposes fixed-tail
marginal ES (a subgradient when there are ties) and weight-times-marginal ES.

Correlation, covariance, weighted volatility components and factor exposure
are descriptive **per input bar** simple-return statistics computed only on
calibration. No annualization is assumed. Proxy beta uses the equal-weight
return of the supplied asset universe, not an independently supplied market
index or multifactor model; when undefined for a constant proxy it is
represented by JSON null. Zero-volatility assets have null correlations.

## Response contract

| Field | Meaning |
|---|---|
| `assets`, `weights` | Ordered input labels and matching named normalized-to-roundoff weights |
| `config`, `calibration` | Effective scenario, chronology, confidence, cost and seed |
| `concentration` | Weight HHI, effective number of equally-weighted assets, largest holding |
| `correlation`, `covariance` | Square matrices in `assets` order |
| `asset_exposures`, `historical` | Per-asset volatility, volatility contribution, equal-weight proxy beta, buy-and-hold marginal/component ES and scenario terminal return quantiles |
| `portfolio`, `buy_and_hold` | Equity fans, terminal returns, drawdowns, VaR/ES, loss frequency, tail sample counts, costs, gross turnover and ES attribution |
| `comparison` | Chosen-policy minus buy-and-hold ES and median return, same-draw marker |
| `assumptions` | Interpretation and simulation limits |

Each fan has `p05`, `p25`, `p50`, `p75` and `p95` vectors including
initial equity at bar zero. Loss attribution is
`es_components.assets` (name-to-number), `es_components.transaction_cost`
and `es_components.total`. Portable JSON contains no NaN or infinity.

## Verification

Tests cover named 90/10 weights, exact accounting of a known fee and all
path-wise gains, expected shortfall reconciliation, fractional tail weighting
with ties, single and constant assets, no terminal rebalance, invalid input,
reproducibility and strict JSON serialization. These are simulated accounting
contrasts, not evidence of actual strategy profitability.
