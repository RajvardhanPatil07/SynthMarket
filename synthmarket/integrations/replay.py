"""Deterministic historical replay and independent single-asset ledger reconciliation.

The scalar reference is deliberately separate from the vector-oriented execution
engine. It tests a narrow common execution policy, not broker emulation,
historical predictive performance, or agreement with an unrun external engine.
"""

from __future__ import annotations

import json
import math
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..execution import ExecutionConfig, run_execution_backtest
from ..strategies import make_strategy_spec
from ..validation.ohlc import REQUIRED_COLUMNS, validate_ohlcv
from .external import write_lean_daily_equity

SHORT_WINDOW, LONG_WINDOW = 10, 30
INITIAL_CASH = 10_000.0
PARTICIPATION = 0.1
SPREAD_BPS = 2.0
SLIPPAGE_BPS = 2.0
_MAX_BARS = 2_000
_RTOL, _ATOL = 1e-9, 1e-8
_FILL_FIELDS = (
    "quantity", "requested_quantity", "unfilled_quantity", "volume_capacity",
    "reference_price", "fill_price", "notional", "fee", "price_impact",
)
_MARK_FIELDS = (
    "cash", "quantity", "close", "equity", "target_weight", "fees",
    "price_impact", "turnover", "fill_count",
)


def _validated_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Replay requires a single OHLCV DataFrame with a DatetimeIndex.")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing or frame.index.hasnans:
        raise ValueError("Replay dates must be unique, chronological and nonmissing.")
    if not 2 <= len(frame) <= _MAX_BARS:
        raise ValueError(f"Replay requires between 2 and {_MAX_BARS} bars.")
    if frame.columns.has_duplicates or not set(REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError("Replay requires unique Open, High, Low, Close and Volume columns.")
    selected = frame[list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="raise").astype(float)
    validate_ohlcv(selected, raise_on_error=True)
    return selected


def _config(fee_bps: float) -> ExecutionConfig:
    if isinstance(fee_bps, bool) or not math.isfinite(fee_bps) or not 0 <= fee_bps <= 100:
        raise ValueError("Replay fee_bps must be between zero and 100.")
    return ExecutionConfig(
        initial_cash=INITIAL_CASH,
        fee_bps=float(fee_bps),
        spread_bps=SPREAD_BPS,
        slippage_bps=SLIPPAGE_BPS,
        max_participation=PARTICIPATION,
        rebalance_frequency="daily",
    )


def _date(value: Any) -> str:
    return pd.Timestamp(value).isoformat()


def _reference_events(frame: pd.DataFrame, config: ExecutionConfig) -> list[dict[str, Any]]:
    """Scalar ledger using only completed bars for a decision and prior volume.

    No call to the existing strategy, signal generator, or execution engine.
    The policy is a daily long-or-cash rebalance with fractional shares.
    """
    cash, shares = config.initial_cash, 0.0
    closes: list[float] = []
    prior_volume = 0.0
    prior_date: str | None = None
    events: list[dict[str, Any]] = []
    fee_rate = config.fee_bps / 10_000
    # Half quoted spread plus adverse slippage, once per side.
    impact_rate = (config.spread_bps / 2 + config.slippage_bps) / 10_000
    for timestamp, bar in frame.iterrows():
        date = _date(timestamp)
        opening, closing, volume = float(bar.Open), float(bar.Close), float(bar.Volume)
        target_weight = 0.0
        bar_fee, bar_impact, turnover = 0.0, 0.0, 0.0
        filled = 0
        if prior_date is not None:
            # Last element of closes is the previous completed bar, not today.
            if len(closes) >= LONG_WINDOW:
                short_mean = math.fsum(closes[-SHORT_WINDOW:]) / SHORT_WINDOW
                long_mean = math.fsum(closes[-LONG_WINDOW:]) / LONG_WINDOW
                target_weight = float(short_mean > long_mean)
            open_equity = cash + shares * opening
            desired = open_equity * target_weight / opening - shares
            side = "buy" if desired > 0 else "sell"
            capacity = prior_volume * config.max_participation
            quantity = min(abs(desired), capacity)
            price = opening * (1 + impact_rate if side == "buy" else 1 - impact_rate)
            if side == "buy":
                quantity = min(quantity, max(0.0, cash) / (price * (1 + fee_rate)))
            else:
                quantity = min(quantity, shares)
            if quantity > 1e-12:
                notional = quantity * price
                bar_fee = notional * fee_rate
                bar_impact = quantity * abs(price - opening)
                turnover = quantity * opening / max(open_equity, 1e-12)
                if side == "buy":
                    cash -= notional + bar_fee
                    shares += quantity
                else:
                    cash += notional - bar_fee
                    shares -= quantity
                filled = 1
                events.append({
                    "event": "fill", "date": date, "signal_date": prior_date,
                    "side": side, "quantity": quantity, "requested_quantity": abs(desired),
                    "unfilled_quantity": max(0.0, abs(desired) - quantity),
                    "volume_capacity": capacity, "reference_price": opening,
                    "fill_price": price, "notional": notional, "fee": bar_fee,
                    "price_impact": bar_impact,
                })
            if -1e-8 * config.initial_cash < cash < 0:
                cash = 0.0
        events.append({
            "event": "mark", "date": date, "cash": cash, "quantity": shares,
            "close": closing, "equity": cash + shares * closing,
            "target_weight": target_weight, "fees": bar_fee,
            "price_impact": bar_impact, "turnover": turnover, "fill_count": filled,
        })
        closes.append(closing)
        prior_volume, prior_date = volume, date
    return events


def _internal_events(frame: pd.DataFrame, config: ExecutionConfig) -> list[dict[str, Any]]:
    strategy = make_strategy_spec(
        "sma_crossover", {"short_window": SHORT_WINDOW, "long_window": LONG_WINDOW}
    )
    report = run_execution_backtest(frame, strategy, config)
    fills: dict[str, list[dict[str, Any]]] = {}
    for row in report.fills.to_dict(orient="records"):
        date = _date(row["date"])
        normalized = {
            "event": "fill", "date": date, "signal_date": _date(row["signal_date"]), "side": row["side"],
            **{field: float(row[field]) for field in _FILL_FIELDS},
        }
        fills.setdefault(date, []).append(normalized)
    holdings = report.holdings.reset_index().set_index("date")
    events: list[dict[str, Any]] = []
    for _, row in report.equity_curves.reset_index().iterrows():
        date = _date(row.date)
        holding = holdings.loc[row.date]
        events.extend(fills.get(date, []))
        events.append({
            "event": "mark", "date": date, "cash": float(row.cash),
            "quantity": float(holding.quantity), "close": float(row.Close),
            "equity": float(row.equity), "target_weight": float(holding.target_weight),
            "fees": float(row.fees), "price_impact": float(row.price_impact),
            "turnover": float(row.turnover), "fill_count": int(row.fills),
        })
    return events


def reconcile_market_events(
    expected: Sequence[Mapping[str, Any]], observed: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare ordered normalized fills then close marks; return first difference.

    Callers can normalize external replay output to these fields. A matching
    ledger only verifies the shared policy and supplied events.
    """
    def difference(index: int, field: str, left: Any, right: Any, reason: str) -> dict[str, Any]:
        return {
            "status": "diverged", "matches": False, "compared_events": index,
            "first_divergence": {
                "event_index": index, "field": field, "expected": left, "observed": right,
                "date": expected[index].get("date") if index < len(expected) else observed[index].get("date"),
                "reason": reason,
            },
        }

    if not expected and not observed:
        raise ValueError("Cannot verify two empty ledgers.")
    for index, (left, right) in enumerate(zip(expected, observed, strict=False)):
        event = left.get("event")
        if event not in {"fill", "mark"}:
            raise ValueError("Expected ledger must contain only fill and mark events.")
        text_fields = ("event", "date", "signal_date", "side") if event == "fill" else ("event", "date")
        numeric_fields = _FILL_FIELDS if event == "fill" else _MARK_FIELDS
        for field in text_fields:
            if field not in left or field not in right or left[field] != right[field]:
                return difference(index, field, left.get(field), right.get(field), "Event identity or causal timing")
        for field in numeric_fields:
            a, b = left.get(field), right.get(field)
            if a is None or b is None:
                return difference(index, field, a, b, "Missing or nonnumeric accounting field")
            try:
                av, bv = float(a), float(b)
            except (TypeError, ValueError):
                return difference(index, field, a, b, "Missing or nonnumeric accounting field")
            if not math.isfinite(av) or not math.isfinite(bv):
                return difference(index, field, None, None, "Nonfinite accounting field")
            if not math.isclose(av, bv, rel_tol=_RTOL, abs_tol=_ATOL):
                reason = (
                    "Position, liquidity, or order sizing differs" if field in {
                        "quantity", "target_weight", "requested_quantity", "unfilled_quantity", "volume_capacity"
                    } else "Cash, fee, pricing or mark-to-market accounting differs"
                )
                return difference(index, field, av, bv, reason)
    if len(expected) != len(observed):
        index = min(len(expected), len(observed))
        return difference(
            index, "event", expected[index].get("event") if index < len(expected) else None,
            observed[index].get("event") if index < len(observed) else None,
            "Missing or extra event",
        )
    return {"status": "matched", "matches": True, "compared_events": len(expected), "first_divergence": None}


def synthetic_replay_fixture(seed: int = 42) -> pd.DataFrame:
    """Independent trend/reversal fixture with gaps and limited liquidity.

    Explicitly artificial business-day labels, not a verified exchange calendar.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Replay seed must be an integer from zero to 2**32 - 1.")
    rng = np.random.default_rng(seed)
    n = 96
    drift = np.repeat([0.012, -0.018, 0.009, -0.01], 24)
    closes = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, n)))
    opens = np.r_[closes[0], closes[:-1]] * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame({
        "Open": opens, "High": np.maximum(opens, closes) * 1.004,
        "Low": np.minimum(opens, closes) * 0.996, "Close": closes,
        # Capacity of 2–18 shares produces partial fills for a 10k account.
        "Volume": rng.integers(20, 180, n),
    }, index=pd.bdate_range("2000-01-03", periods=n, name="Date"))


def _replay(frame: pd.DataFrame, config: ExecutionConfig) -> dict[str, Any]:
    expected, observed = _reference_events(frame, config), _internal_events(frame, config)
    # Don't serialize unbounded/nonfinite financial arithmetic as JSON.
    for event in (*expected, *observed):
        if any(isinstance(value, float) and not math.isfinite(value) for value in event.values()):
            raise ValueError("Replay prices or quantities exceed the supported numerical range.")
    reconciliation = reconcile_market_events(expected, observed)
    marks = [event for event in observed if event["event"] == "mark"]
    reference_marks = [event for event in expected if event["event"] == "mark"]
    reference_by_date = {event["date"]: event for event in reference_marks}
    fills = [event for event in observed if event["event"] == "fill"]
    return {
        **reconciliation,
        "bars": len(frame), "fill_count": len(fills),
        "partial_fill_count": sum(fill["unfilled_quantity"] > _ATOL for fill in fills),
        "final_equity": marks[-1]["equity"], "reference_final_equity": reference_marks[-1]["equity"],
        "total_fees": sum(fill["fee"] for fill in fills),
        "total_price_impact": sum(fill["price_impact"] for fill in fills),
        "equity_curve": [
            {"date": mark["date"], "internal": mark["equity"],
             "reference": reference_by_date.get(mark["date"], {}).get("equity"),
             "cash": mark["cash"], "quantity": mark["quantity"]}
            for mark in marks
        ],
        "fills": fills,
    }


def market_replay_report(frame: pd.DataFrame, *, fee_bps: float = 5, seed: int = 42) -> dict[str, Any]:
    """Reconcile actual supplied OHLCV and a separate simulated stress fixture.

    No network calls or optional backtesting engine imports are used on this
    hosted path. Native verification requires running the external fixtures.
    """
    frame = _validated_frame(frame)
    config = _config(fee_bps)
    input_report = _replay(frame, config)
    synthetic = _replay(synthetic_replay_fixture(seed), config)
    return {
        **input_report,
        "status": "matched" if input_report["matches"] and synthetic["matches"] else "diverged",
        "matches": input_report["matches"] and synthetic["matches"],
        "first_divergence": (
            {"dataset": "supplied", **input_report["first_divergence"]} if input_report["first_divergence"] else
            {"dataset": "synthetic_fixture", **synthetic["first_divergence"]} if synthetic["first_divergence"] else None
        ),
        "config": {**config.to_dict(), "short_window": SHORT_WINDOW, "long_window": LONG_WINDOW, "seed": int(seed)},
        "synthetic": {
            key: synthetic[key] for key in (
                "status", "matches", "first_divergence", "compared_events", "bars",
                "fill_count", "partial_fill_count", "final_equity", "reference_final_equity", "total_fees",
            )
        },
        "engine_checks": [
            {"engine": "Independent scalar reference", "status": "matched" if input_report["matches"]
             and synthetic["matches"] else "diverged", "scope": "Supplied OHLCV and simulated 96-bar fixture"},
            {"engine": "QuantConnect LEAN", "status": "not_run", "scope": "Optional local fixture and ledger export"},
            {"engine": "NautilusTrader", "status": "not_run", "scope": "Optional native bar transport / local replay"},
        ],
        "assumptions": [
            "No broker connection or live orders.",
            "Single-asset, daily long-or-cash SMA 10/30 strategy, fractional shares.",
            "Signals use completed closes; fills at next opening price with prior-bar volume capacity.",
            "Each fill includes half-spread and slippage once plus a proportional fee.",
            "Equity is marked to close; no forced liquidation or inferred intrabar execution.",
            "The simulated fixture is independent of supplied data and not historical performance.",
            "Matching two ledgers establishes numerical agreement for this shared policy, not market realism.",
            "Native engine runs are not claimed; external calendars, quantities and fill conventions may differ.",
        ],
    }


def write_market_replay_fixture(
    frame: pd.DataFrame, destination: str | Path, *, fee_bps: float = 5,
    include_lean: bool = False,
) -> Path:
    """Write a local immutable fixture with bars, canonical configuration and ledger.

    If requested, LEAN conversion needs caller-confirmed timezone-naive US
    session dates. For Nautilus use explicit timezone-aware bar-close timestamps.
    No external engine is launched here.
    """
    frame = _validated_frame(frame)
    config = _config(fee_bps)
    if include_lean and (frame.index.tz is not None or not (frame.index == frame.index.normalize()).all()):
        raise ValueError("LEAN requires verified timezone-naive midnight US session labels.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    fixture_path = destination / "expected-ledger.json"
    payload = {
        "schema_version": 1, "purpose": "research-fixture; no live broker",
        "configuration": {**config.to_dict(), "short_window": SHORT_WINDOW, "long_window": LONG_WINDOW},
        "events": _reference_events(frame, config),
        "tolerance": {"relative": _RTOL, "absolute": _ATOL},
        "index_tz": str(frame.index.tz) if frame.index.tz is not None else None,
        "native_execution_verified": False,
    }
    frame.to_csv(destination / "bars.csv", index_label="Date")
    fixture_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if include_lean:
        write_lean_daily_equity(frame, destination / "lean-data", "SYNTH")
    return fixture_path


def native_engine_availability() -> dict[str, Any]:
    """Dependency discovery alone does not establish an engine test."""
    return {
        "nautilus_import_available": find_spec("nautilus_trader") is not None,
        "native_execution_verified": False,
        "note": "Run a local engine and reconcile exported events separately.",
    }


def run_native_nautilus_fixture(*, fee_bps: float = 5, seed: int = 42) -> dict[str, Any]:
    """Run a real optional Nautilus backtest on the same synthetic fixture.

    Native Equity supports whole shares, 4-decimal prices and cent-rounded USD
    fees. These deliberately visible differences are not treated as parity.
    Synthetic open/close timestamps are explicit, not a real exchange calendar.
    No optional dependency is imported on the hosted replay path.
    """
    from decimal import Decimal
    from importlib.metadata import version

    try:
        from nautilus_trader.backtest.config import BacktestEngineConfig
        from nautilus_trader.backtest.engine import BacktestEngine
        from nautilus_trader.config import LoggingConfig
        from nautilus_trader.model import BarType, InstrumentId, Money, Price, Quantity, QuoteTick, Symbol, Venue
        from nautilus_trader.model.currencies import USD
        from nautilus_trader.model.enums import AccountType, OmsType, OrderSide, TimeInForce
        from nautilus_trader.model.instruments import Equity
        from nautilus_trader.trading.strategy import Strategy
    except ImportError as exc:
        raise ImportError("Install a compatible NautilusTrader in an isolated local environment.") from exc

    from .external import to_nautilus_bars

    config = _config(fee_bps)
    fixture = synthetic_replay_fixture(seed)
    frame = fixture.copy()
    frame.index = frame.index.tz_localize("UTC") + pd.Timedelta(hours=21)
    expected = _reference_events(fixture, config)
    fee = Decimal(str(config.fee_bps / 10_000))
    impact = (config.spread_bps / 2 + config.slippage_bps) / 10_000
    venue = Venue("SIM")
    instrument = Equity(
        InstrumentId(Symbol("SYNTH"), venue), Symbol("SYNTH"), USD,
        4, Price(0.0001, precision=4), Quantity.from_int(1), 0, 0, maker_fee=fee, taker_fee=fee,
    )
    bar_type = BarType.from_str("SYNTH.SIM-1-DAY-LAST-EXTERNAL")
    bars = to_nautilus_bars(frame, bar_type, instrument)
    quotes = []
    open_data: dict[int, tuple[str, float]] = {}
    close_dates: dict[int, str] = {}
    for index, (timestamp, row) in enumerate(frame.iterrows()):
        open_ns = int((timestamp - pd.Timedelta(hours=6, minutes=30)).value)
        close_ns = int(timestamp.value)
        date = _date(fixture.index[index])
        opening = float(row.Open)
        open_data[open_ns] = date, opening
        close_dates[close_ns] = date
        # Orders are bounded by the previous bar's completed volume in the
        # strategy itself. A large quote size avoids a second arbitrary cap.
        quotes.append(QuoteTick(
            instrument.id, Price(opening * (1 - impact), precision=4),
            Price(opening * (1 + impact), precision=4),
            Quantity.from_int(100_000), Quantity.from_int(100_000), open_ns, open_ns,
        ))

    class FixtureStrategy(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.closes: list[float] = []
            self.last_volume = 0.0
            self.last_date: str | None = None
            self.events: list[dict[str, Any]] = []
            self.target_weight = 0.0
            self.pending: dict[str, Any] = {}
            self.bar_fee = self.bar_impact = self.bar_turnover = 0.0
            self.fill_count = 0

        def balances(self) -> tuple[float, float]:
            account = self.portfolio.account(venue)
            if account is None or account.balance_total(USD) is None:
                raise RuntimeError("Native simulator did not provide a USD account balance.")
            return account.balance_total(USD).as_double(), float(self.portfolio.net_position(instrument.id))

        def on_start(self) -> None:
            self.subscribe_quote_ticks(instrument.id)
            self.subscribe_bars(bar_type)

        def on_quote_tick(self, tick: Any) -> None:
            self.bar_fee = self.bar_impact = self.bar_turnover = 0.0
            self.fill_count = 0
            date, opening = open_data[int(tick.ts_event)]
            if len(self.closes) >= LONG_WINDOW:
                fast = math.fsum(self.closes[-SHORT_WINDOW:]) / SHORT_WINDOW
                slow = math.fsum(self.closes[-LONG_WINDOW:]) / LONG_WINDOW
                self.target_weight = float(fast > slow)
            cash, quantity = self.balances()
            equity = cash + quantity * opening
            desired = equity * self.target_weight / opening - quantity
            capacity = self.last_volume * config.max_participation
            buying = desired > 0
            size = min(abs(desired), capacity)
            if buying:
                size = min(size, max(0.0, cash) / (tick.ask_price.as_double() * (1 + float(fee))))
            else:
                size = min(size, quantity)
            # Native Equity explicitly does not permit fractional shares.
            whole_size = math.floor(size)
            if whole_size > 0:
                self.pending = {
                    "date": date, "signal_date": self.last_date, "opening": opening,
                    "equity": equity, "desired": abs(desired), "capacity": capacity,
                }
                self.submit_order(self.order_factory.market(
                    instrument.id, OrderSide.BUY if buying else OrderSide.SELL,
                    Quantity.from_int(whole_size), time_in_force=TimeInForce.IOC,
                ))

        def on_order_filled(self, event: Any) -> None:
            pending = self.pending
            if open_data[int(event.ts_event)][0] != pending["date"]:
                raise RuntimeError("Native order fill did not occur at its requested fixture opening.")
            quantity, price = event.last_qty.as_double(), event.last_px.as_double()
            commission = event.commission.as_double()
            price_impact = quantity * abs(price - pending["opening"])
            self.bar_fee += commission
            self.bar_impact += price_impact
            self.bar_turnover += quantity * pending["opening"] / max(pending["equity"], 1e-12)
            self.fill_count += 1
            self.events.append({
                "event": "fill", "date": pending["date"], "signal_date": pending["signal_date"],
                "side": "buy" if event.order_side == OrderSide.BUY else "sell",
                "quantity": quantity, "requested_quantity": pending["desired"],
                "unfilled_quantity": max(0.0, pending["desired"] - quantity),
                "volume_capacity": pending["capacity"], "reference_price": pending["opening"],
                "fill_price": price, "notional": quantity * price, "fee": commission,
                "price_impact": price_impact, "native_timestamp_ns": int(event.ts_event),
            })

        def on_bar(self, bar: Any) -> None:
            closing = bar.close.as_double()
            self.closes.append(closing)
            self.last_volume = bar.volume.as_double()
            self.last_date = close_dates[int(bar.ts_event)]
            cash, quantity = self.balances()
            self.events.append({
                "event": "mark", "date": self.last_date, "cash": cash, "quantity": quantity,
                "close": closing, "equity": cash + quantity * closing, "target_weight": self.target_weight,
                "fees": self.bar_fee, "price_impact": self.bar_impact,
                "turnover": self.bar_turnover, "fill_count": self.fill_count,
                "native_timestamp_ns": int(bar.ts_event),
            })

    strategy = FixtureStrategy()
    engine = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    try:
        engine.add_venue(
            venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.CASH,
            base_currency=USD, starting_balances=[Money(INITIAL_CASH, USD)],
            bar_execution=False,
        )
        engine.add_instrument(instrument)
        engine.add_data(bars)
        engine.add_data(quotes)
        engine.add_strategy(strategy)
        engine.run()
        native_result = engine.get_result()
        observed = strategy.events
    finally:
        engine.dispose()

    reference_fills = [event for event in expected if event["event"] == "fill"]
    actual_fills = [event for event in observed if event["event"] == "fill"]
    reference_marks = [event for event in expected if event["event"] == "mark"]
    actual_marks = [event for event in observed if event["event"] == "mark"]
    if len(actual_marks) != len(frame):
        raise RuntimeError("Native engine did not deliver every fixture bar.")
    if reference_fills or actual_fills:
        fill_comparison = reconcile_market_events(reference_fills, actual_fills)
    else:
        fill_comparison = {"status": "no_fills", "matches": None, "first_divergence": None}
    return {
        "engine": "NautilusTrader", "version": version("nautilus-trader"),
        "native_run_completed": True,
        "native_parity_verified": reconcile_market_events(expected, observed)["matches"],
        "native_iterations": int(native_result.iterations),
        "native_orders": int(native_result.total_orders),
        "seed": int(seed), "fee_bps": config.fee_bps,
        "comparison": reconcile_market_events(expected, observed), "fill_comparison": fill_comparison,
        "reference": {
            "bars": len(reference_marks), "fills": len(reference_fills),
            "final_equity": reference_marks[-1]["equity"], "final_cash": reference_marks[-1]["cash"],
            "final_quantity": reference_marks[-1]["quantity"],
            "total_fees": sum(event["fee"] for event in reference_fills),
        },
        "native": {
            "bars": len(actual_marks), "fills": len(actual_fills),
            "final_equity": actual_marks[-1]["equity"], "final_cash": actual_marks[-1]["cash"],
            "final_quantity": actual_marks[-1]["quantity"],
            "total_fees": sum(event["fee"] for event in actual_fills),
        },
        "native_events": observed,
        "differences": [
            "Native Equity uses integer shares; the reference supports fractional quantities.",
            "Native quotes and bar prices are rounded to four decimal places.",
            "Native USD balances and fees are reported in cents.",
            "The opening quote and close events are synthetic and calendar labels are not actual US sessions.",
            "The report displays actual native discrepancies rather than normalizing them away.",
        ],
    }
