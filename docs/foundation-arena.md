# Foundation model research

The hosted Foundation Arena compares actual block bootstrap and Student-t GARCH
forecasts with pinball loss, median absolute error, interval coverage and width,
empirical CRPS and joint-path energy score. Fit uses the first 70% of the input
only. Forecast origins receive preceding observations, not future price values,
with nonoverlapping blocks scored over at most twelve origins. The demo input is
synthetic; the scores are not predictive or trading evidence on real markets.

The optional local `evaluate_external_forecaster` contract accepts a caller-loaded
predictor, pinned model identity and weight revision, cutoff evidence and weight
license. It refuses unknown or overlapping cutoffs. Return cumulative log-return
paths or three ordered marginal quantiles at 5%, 50%, and 95%. Use the
`KronosModel` adapter with individual draws for joint paths; do not interpret
TimesFM marginal quantiles as a joint trajectory. A caller must independently
verify license and cutoff, and adapt forecasting to the exact asset timestamps.
See [Kronos](https://github.com/shiyu-coder/Kronos) and
[TimesFM](https://github.com/google-research/timesfm). Self-hosted TimesFM 3.0
weights have non-commercial/non-production restrictions.

No external weights are downloaded or evaluated by the hosted service. Its local
forecast contract tests use explicitly synthetic fakes, not external model
results.
