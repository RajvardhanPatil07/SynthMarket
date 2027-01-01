# Factor Lab

The Factor Lab asks a reproducible research question: **which member of a
small, predefined signal family had the best cost-adjusted validation result,
and what happened when that fixed decision was evaluated on untouched test
observations?** It is an exploratory simulation, not a factor discovery claim,
a trading system, or an investment recommendation.

```python
from synthmarket.evaluation.factors import factor_lab
from synthmarket.research import sample_market

# The included market is simulated, not historical.
report = factor_lab(sample_market()[["Close"]], horizon=5, fee_bps=5, seed=42)
print(report["selected_candidate"], report["final_test"]["metrics"])
```

For cross-sectional research, pass chronological, aligned positive closes,
one unique column per asset. The local routine accepts 160–20,000 rows and
1–50 assets; the hosted workspace applies its smaller input limits. There are no
downloads, filling of missing price values, or licensed market data included.
Supply point-in-time-correct, survivorship-aware data for historical research.

## Eight predeclared factors

| Family | Lookbacks | Score |
| --- | --- | --- |
| Momentum | 5, 10, 20 | Trailing cumulative log return |
| Reversal | 1, 3, 5 | Negative trailing cumulative log return |
| Volatility contraction | 5, 10 | Previous window's log-return standard deviation minus the most recent window's |

Every factor uses the same 20-bar initial warmup. A fixed multi-asset rule
ranks on the latest completed close and buys the highest-scoring half
(rounding up), with equal planned weights and pro-rata allocation of boundary
ties. A one-asset rule is long when the score is positive, otherwise cash.
These are intentionally simple, long-only rules with no leverage or broker
connectivity. Other factor families, market calendars, execution modeling,
transaction taxes, financing, share-lot constraints and capacity are outside
this close-only diagnostic.

## Split, execution and inference

- Raw observations are split 60/20/20 by time before ranking. A decision at
  close *t* uses only completed closes through *t*. Execution occurs at the
  next observed close *t+1*, and the position is valued at *t+1+h*. The
  following entry begins at that exit, making target returns non-overlapping.
  Targets never span a split boundary. Prior data may warm up a factor but
  every split starts from cash. The result records the actual decision, entry,
  and last exit dates.
- Cost is the declared one-way fee in basis points multiplied by the absolute
  sum of asset weight changes. Prior weights drift with asset returns before
  rebalance. We apply this fee fraction to the pre-trade portfolio value, then
  the new portfolio's gross return. This is a weight-based approximation,
  not a cash-share order ledger. Cash earns zero; final positions are marked
  to market without a forced liquidation fee. Net total and per-period mean
  return, turnover, positive period fraction and maximum drawdown are reported.
- All eight candidates are evaluated in train and validation. The largest
  mean **net** validation holding-period return selects a winner, with ties
  broken by declared candidate order. Only that candidate is evaluated in the
  final test. Repeatedly choosing configs from final test results makes the
  test no longer blind; preserve a separate locked evaluation for real studies.
- Cross-sectional information coefficient (IC) is the mean date-level
  Spearman correlation between factor and subsequent log-return ranks.
  Constant cross sections are omitted; the usable date count is disclosed.
  With one asset, use a separate time-series Spearman diagnostic across
  the decision dates, not a fabricated cross-sectional IC.
- From eight or more usable non-overlapping observations, validation IC
  p-values use an approximate two-sided mean-IC t test (cross-sectional) or
  Spearman test (single-asset). Constant IC samples or insufficient observations
  are unavailable. Benjamini–Hochberg adjusted p-values cover the eight
  attempted candidates, including untestable hypotheses counted as p=1
  internally. Overlapping factor lookbacks, serial dependence, shared assets,
  and correlated hypotheses can invalidate nominal p-values and FDR control;
  treat the 10% flags as exploratory screening only, never as proof of alpha.
- The development-only exploratory CSCV diagnostic uses six equal contiguous
  blocks of non-overlapping train/validation returns, with at least four
  observations per block. It evaluates 20 complementary half-block
  partitions: choose the largest mean net return in one half and inspect its
  rank in the complement. The reported rate counts a midrank at or below the
  median as a failure. Unequal trailing block remainder is discarded.
  Timing-dependent portfolios, few market regimes, serial dependence, and
  future-relative development block ordering limit the diagnostic. It does
  not replace chronological validation or imply the probability of future loss.
  Insufficient data and indistinguishable candidates return unavailable values.
- The independent, fixed synthetic augmentation diagnostic compares
  equal-example real-only, synthetic-only and mixed ridge regression learners
  (one-step log returns). The synthetic data come exclusively from a
  train-fitted joint block bootstrap. All three learners are evaluated once
  on the same final test returns. This is **prediction utility**, separate from
  the selected factor's trading simulation, not another candidate-selection
  criterion or evidence of better financial performance.

## Report interface

`factor_lab(prices, *, seed=42, horizon=5, fee_bps=5)` returns strict-JSON
compatible Python data: `selected_candidate`, `selection_metric`,
`candidates` (each with train/validation metrics and validation BH values),
`final_test` (only the selected candidate), `split`, `pbo`,
`augmentation_utility`, and `assumptions`. No undefined metric is replaced
with zero.

The research methods are inspired by the emphasis on controlled factor
evaluation and auditable experimentation in
[QuantDinger](https://github.com/OpenByteInc/QuantDinger) and
[Vibe-Trading](https://github.com/HKUDS/Vibe-Trading). This is an original,
dependency-light implementation; no third-party strategy code is bundled.
