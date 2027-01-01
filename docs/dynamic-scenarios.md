# Dynamic dependence and calibrated scenario research

SynthMarket's original multivariate Student-t GARCH assumes constant conditional
correlation. The new dynamic lab compares a two-stage **Gaussian, variance-targeted
GARCH(1,1) / Dynamic Conditional Correlation (DCC)(1,1)** baseline with a matched
constant-correlation alternative. It does not supersede the heavy-tail Student-t
or GJR baselines. The DCC model captures one mechanism for changing asset
dependence; its Gaussian assumptions restrict heavy-tail realism.

    from synthmarket.evaluation.dynamic import dynamic_scenario_report

    # aligned_closes: sorted, unique date index; one column per asset, finite
    # positive actual closes; user is responsible for calendar and adjustment.
    report = dynamic_scenario_report(
        aligned_closes, seed=42, horizon=20, n_paths=50,
    )
    assert report["dependence"]["diagnostics"]["minimum_correlation_eigenvalue"] > 0
    print(report["model"]["dcc"])
    print(report["comparison"])
    print(report["calibration"]["levels"])

## Method and boundaries

- Input: 160–2,000 aligned close rows, one to six unique assets. Horizon
  must be 1–120 and fit entirely within both calibration and holdout.
  Paths are bounded to 10–160 and the seed to an unsigned 32-bit integer.
  The computational path uses existing NumPy/SciPy/pandas dependencies only.
  Positive finite prices and ordered unique dates are checked; calendars and
  data rights belong to the input provenance workflow. An extreme price step
  beyond the supported numerical range is rejected explicitly.
- Use close-to-close log returns indexed by their destination date. Split
  returns chronologically 60%/20%/20% (integer floor boundaries). The first
  stage fits each marginal's mean and normalized Gaussian variance-targeted
  GARCH parameters on training returns only. Variance is
  h[t] = omega + alpha * e[t-1]^2 + beta * h[t-1];
  omega = train_variance * (1 - alpha - beta). A positive variance floor
  handles constant-value inputs. Training GARCH persistence is constrained
  below 0.996. Failed or inadmissible optimization falls back to constant
  variance rather than claiming an estimate.
- Standardize training residuals using these fitted marginal variances.
  Estimate a regularized training second-moment target Qbar. The DCC
  recursion is Q[t] = (1-a-b) Qbar + a z[t-1] z[t-1]' + b Q[t-1].
  Normalize Q[t] to correlation R[t], then recover the conditional covariance
  diag(sqrt(h[t])) R[t] diag(sqrt(h[t])). Nonnegative a,b
  and a+b <= 0.995 retain a strictly positive contribution from the
  regularized covariance target. Near-singular targets are regularized by
  flooring their eigenvalues; the report checks eigenvalues. Negative or
  non-finite eigenvalues outside the supported numerical range are rejected.
  With one asset DCC is not applicable; with an optimizer fallback the
  report explicitly marks the constant model rather than presenting it as
  an estimated DCC.
- No fitting, preprocessing normalization, or parameter selection uses
  calibration or holdout data. Prequential state updates occur only after
  observing each corresponding return. Training-period conditional series
  are retrospective fitted diagnostics. The DCC and CCC one-step holdout
  Gaussian negative log likelihood uses the same marginals and same
  holdout rows. Lower NLL is a conditional density score, not a statement
  of strategy profitability. A negative log likelihood can be negative for
  continuous densities in log-return units.

## Horizon calibration

The target is the cumulative **geometric equal-weight basket log return**
(sum of asset-average log returns across the horizon), not the equity of a
cost-aware arithmetic-weight portfolio. For each origin, forecast mean is
the training marginal mean times horizon; horizon variance is approximated
by iterating expected marginal variances and DCC using current correlation
for the expected standardized innovation outer product. This is an
expectation approximation, not an exact multi-period distribution.

For each complete calibration window, calculate the absolute difference
between realized return and forecast center, divided by forecast scale.
Use the ordered score with index ceil((n+1) * confidence) (one-based) to
form symmetric intervals for 80%, 90%, and 95% nominal levels. If the rank
exceeds the number of available calibration windows, return null bounds,
coverage and multiplier with status insufficient_calibration_windows.
Test windows are drawn entirely from the holdout; no outcomes there are used
to set multipliers. Every origin is chronologically filtered with fixed
parameters; realized outcomes are only used to count covered holdout
windows. The report exposes both the number of overlapping origin windows
and the much smaller number of disjoint windows.

These are descriptive, conformal-style empirical interval diagnostics.
Overlapping windows, serial dependence, structural changes and the small
number of available disjoint windows prevent a distribution-free coverage
guarantee. Do not interpret nominal confidence as a forecast probability.

## Scenario replay

Conditional Gaussian draws begin from the latest filtered covariance and
evolve the GARCH and DCC states separately for each simulated path. The
base fan is the exponentiated geometric-basket accumulated log return.
No fees or trading fills are modeled. The comparison stress fan overlays the
worst geometric-basket return day exclusively from training as an additional
one-time shock at the first simulated step. The same simulated innovations
are reused; this isolates the effect of the disclosed overlay rather than
resimulating or claiming that it drives model covariance. The historical date,
each original asset log return, and the implied basket simple return are
included. If the worst training day was positive, the overlay is positive:
this is an empirical stress illustration, not an assumed crash probability.

The report exposes fan quantiles, terminal returns, drawdown, and empirical
simulated loss frequency. None is a real-market probability or investment
recommendation. For weighted holdings, actual rebalance costs and attribution,
use the portfolio risk lab.

**Reference:** Engle and Sheppard, *Theoretical and Empirical Properties of
Dynamic Conditional Correlation Multivariate GARCH* (2001),
[working paper](https://www.nber.org/papers/w8554).
