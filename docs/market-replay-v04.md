# Market Replay and ledger reconciliation

SynthMarket's replay is retrospective **research**, not a forecast, a broker or
a claim of executable real-world fills. It uses complete OHLCV bars. Validate
market holidays, time zone, adjustments, data licensing and timestamp provenance
outside this fixture before interpreting any user-supplied results.

## Hosted CPU mode

```python
from synthmarket.integrations.replay import market_replay_report
from synthmarket.research import sample_market

report = market_replay_report(sample_market(), fee_bps=5, seed=42)
print(report["status"], report["first_divergence"])
```

The existing execution engine and a separately implemented scalar Python ledger
replay the same single-asset policy (both use 10/30 SMA crossover, daily
long-or-cash targets, $10,000 starting cash, next-opening fill, 10% prior-bar
volume cap, fractional shares, no borrowing, 2 bps spread, 2 bps adverse
slippage, configurable 0–100 bps fees and close-marked equity). The reference
computes SMA, sizing, costs, cash, shares and value without invoking the existing
signal generator or backtesting engine.

No current bar's close or completed volume is used for its opening fill.
The report compares timestamp, previous signal date, side, requested quantity,
actual quantity, remaining quantity, available estimated volume, reference and
fill prices, fees, price impact, cash, shares, close mark, equity, target and
turnover. It reports the first divergence, including the reason category and
field. Numeric comparisons use relative tolerance 1e-9 and absolute tolerance
1e-8; exact event identities and timestamps must match. Results include
an independent, explicitly synthetic 96-bar fixture with alternating regimes,
opening gaps and low volumes designed to exercise partial fills and cash
constraints. The seed determines this separate fixture, not the supplied series.

The bundled demo and fixture both reconcile. At seed 42 and 5 bps fees the
fixture produces 32 fills, 30 partial fills, and a final equity of about
$8,063.36 in both implementations. These are fixture results, not actual market
returns or a claim of general engine equivalence. Native engines are marked
`not_run` in the hosted response. No native dependencies or credentials are
required there.

## Optional independent native engine run (NautilusTrader)

The separate local harness drives true `BacktestEngine` events and orders on
the same seed-generated fixture. It explicitly schedules synthetic 14:30 UTC
opening quotes and 21:00 UTC close bars, subscribes to them via a native
strategy, sizes orders using only previous closes/volume and available native
cash, and reads native fill events, account balance and net positions.
Orders execute against adverse bid/ask quotes with proportional fees. It
compares actual fill and mark events to the reference; discrepancies are retained,
not silently erased.

NautilusTrader's Equity instrument has whole-share lots and 4-decimal prices;
USD balance/fee reporting uses cents. The fractional reference deliberately
retains full precision. At seed 42 and 5 bps, an isolated Python 3.12 run with
NautilusTrader 1.231.0 received 96 bars and 96 opening quotes (192 iterations),
executed 32 orders/fills and returned $8,056.45 in equity vs the reference
$8,063.36. First strict difference: source close 101.330662… vs native
101.3307. First fill difference: 10.1 shares vs native 10. The differences
are an informative **native divergence**, not a failed reference check or
verified parity. There is no live broker.

Install optional packages in a separate local environment; do not add the
native engine to Vercel's CPU footprint. Version 1.231.0 requires Python 3.12+.

```bash
python3.12 -m venv .venv-native
. .venv-native/bin/activate
pip install -e . nautilus-trader==1.231.0
python - <<'PY'
import json
from synthmarket.integrations.replay import run_native_nautilus_fixture

print(json.dumps(run_native_nautilus_fixture(seed=42, fee_bps=5), indent=2, allow_nan=False))
PY
```

Only the tested fixture/policy is supported. Custom external fill models,
order-book matching, latency, broker settlements, margin, funding, tick-level
market replay and production equivalence are outside this proof.

## LEAN fixture and external comparison

The external harness creates a new local directory containing the exact input
CSV and reference event ledger with configuration and numeric tolerances:

```python
from synthmarket.integrations.replay import synthetic_replay_fixture, write_market_replay_fixture

bars = synthetic_replay_fixture(seed=42)
fixture = write_market_replay_fixture(bars, "artifacts/replay-example", include_lean=True)
print(fixture)
```

The optional archive `lean-data/equity/usa/daily/synth.zip` uses the existing
LEAN daily data adapter (four-decimal US equity prices, integer volume).
The fixture dates are artificial business-day labels, not verified exchange
sessions. For real supplied data, use `include_lean=True` only when those dates
are verified US session labels (timezone-naive midnight). The caller must
configure an isolated synthetic data root, synthetic ticker/security master
and calendar, explicitly select next-open market order handling, fee and
slippage models and volume policy in LEAN. Do not mix synthetic paths with
real licensed data or present same-close fills as next-open fills.

LEAN itself has not been run in this environment; archive encoding and ledger
fixtures are tested. Exporting a file is not native engine verification. Once
the native engine records are available, normalize them to the schema in
`expected-ledger.json` with each opening fill before that bar's closing mark.
Preserve the original timestamps and never silently fill in missing data. Use
`reconcile_market_events(expected, observed)` to identify the first divergence.
The expected ledger records a single asset's exact cash, position, fees and
opening/closing conventions; a different native rounding or execution policy
may legitimately differ.

Primary adapter references: [LEAN US equity data
format](https://www.quantconnect.com/docs/v2/lean-engine/data-format/us-equity)
and [NautilusTrader backtesting](https://nautilustrader.io/docs/latest/concepts/backtesting/).
