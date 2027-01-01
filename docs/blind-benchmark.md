# Rolling blind benchmark

The existing diagnostic benchmark compares candidate models on both a fixed
validation and fixed test partition. The new blind mode is intended for **model
selection**: candidates are compared on rolling validation folds, the chosen
model is frozen, and only that model is evaluated on a disjoint terminal block.

```python
from synthmarket.evaluation.blind import run_blind_benchmark

report = run_blind_benchmark(
    prices,  # ordered, unique dates; aligned, strictly positive asset closes
    ["block-bootstrap", "student-t-garch", "regime-switching"],
    folds=3,
    n_paths=12,
    horizon=20,
    seed=42,
)
print(report["selected"], report["final"]["status"])
```

## Frozen protocol

1. The last 20% of prices are reserved for terminal evaluation. Around 40% are
   used to initialize the first expanding training window. Non-overlapping
   chronological validation blocks subdivide the development remainder.
2. Every training/validation boundary has an explicit one-price embargo by
   default. Each partition is independently transformed into log returns, so
   no return crosses a boundary. Earlier validation data may enter a later
   expanding training window.
3. All candidates use the same predeclared seeds and generated horizon. If the
   requested horizon is longer than any realized holdout block, reduce it to
   the shortest block; both values are in the manifest. No adaptive
   hyperparameter tuning follows validation. Use a custom local factory to
   supply a fixed configuration, never a factory that can access held-out data.
4. Marginal and tail fidelity metrics use **all** realized holdout returns.
   Temporal and volatility-regime error compares generated paths against
   realized contiguous, matched-horizon windows. The end-aligned window may
   overlap the preceding one; neither paths nor windows are independent
   observations for inference.
5. Rank on a fixed weighted mean of validation KS (0.4), squared-return ACF
   error (0.2), return ACF, leverage, regime frequency and cross-asset
   correlation errors (each 0.1). Divide correlation errors by two to put
   them on a common nominal 0–1 scale. Single-asset inputs omit the
   cross-asset term and renormalize the remaining weights. Average scores
   over all fold/seed runs; ties resolve alphabetically. Candidates with any
   failed validation run are ineligible rather than ranked by partial evidence.
6. Refit the selected model only on the development prefix, preserving the
   terminal embargo, then run the predeclared seeds on the terminal block.
   A failed final evaluation is reported as such; it must not trigger a
   substitution of the next candidate.

## Evidence and limitations

- The protocol stores model names, seeds, horizon, fold count, embargo,
  effective weights, development fingerprint and configuration hash. Keep the
  full dataset fingerprint, environment versions and Git revision with the
  experiment manifest. The selection hash deliberately excludes terminal
  prices and runtime. It is independent of changes to terminal price values.
- Each fold and final report has explicit date/row/return counts, matched
  windows, per-run metrics, fitted-parameter information when adapters expose
  it, and measured runtime. Optimizer convergence is not assumed from the
  existence of fitted parameters.
- Seed/fold means, standard deviations and empirical percentiles describe
  variability in this experiment. They are **not** confidence intervals;
  expanding training histories overlap and time-series observations are
  serially dependent.
- 99% tail estimates use all available realized returns but remain unstable
  for short blocks. The report discloses the nominal expected number of 1%
  tail observations per asset and a sparse-sample flag; these metrics are
  descriptive and are excluded from the ranking objective.
- Only the final chosen candidate has an untouched-block predictive-utility
  diagnostic. The metric is fixed next-return ridge prediction performance,
  not a trading return or outperformance guarantee.
- A terminal block is not a persistent secret. Re-running the same block or
  adapting candidate models, horizon or score after examining terminal
  results invalidates a blind-test claim. For research publication, freeze
  and persist this protocol **before** collecting a fresh final block and
  use a dated dataset with independently verified rights and provenance.

### Explicit two-stage selection and evaluation

If final results should not appear during exploration, request selection-only
and freeze the manifest and winner first. The second request recomputes the
deterministic selection and checks that neither its configuration fingerprint
nor selected name changed before reading terminal prices.

```python
candidates = ["block-bootstrap", "student-t-garch"]
selection = run_blind_benchmark(prices, candidates, evaluate_final=False)
final = run_blind_benchmark(
    prices, candidates,
    expected_selection_manifest_sha256=selection["protocol"]["selection_manifest_sha256"],
    expected_selected=selection["selected"],
)
```

This is a stateless preflight guard, not a cryptographic commitment from
an independent test-data custodian; it cannot prevent repeated final evaluation or
someone inspecting the data outside SynthMarket.
