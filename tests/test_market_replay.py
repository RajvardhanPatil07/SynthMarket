"""Causal event-replay and independent accounting reconciliation tests."""

from __future__ import annotations

import json
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from synthmarket.integrations.replay import (
    market_replay_report,
    reconcile_market_events,
    synthetic_replay_fixture,
    write_market_replay_fixture,
)


def test_reference_replay_matches_internal_on_partial_fill_fixture():
    fixture = synthetic_replay_fixture(42)
    first = market_replay_report(fixture)
    second = market_replay_report(fixture)
    assert first == second
    assert first["matches"] and first["status"] == "matched"
    assert first["compared_events"] == first["bars"] + first["fill_count"]
    assert first["synthetic"]["matches"]
    assert first["final_equity"] == pytest.approx(first["reference_final_equity"])
    assert first["partial_fill_count"] > 0
    assert {fill["side"] for fill in first["fills"]} == {"sell", "buy"}
    assert all(fill["fee"] == pytest.approx(fill["notional"] * 0.0005) for fill in first["fills"])
    assert first["engine_checks"][1]["status"] == "not_run"
    assert first["engine_checks"][2]["status"] == "not_run"
    json.dumps(first, allow_nan=False)


def test_fill_causality_and_prior_liquidity():
    bars = synthetic_replay_fixture(19)
    original = market_replay_report(bars)
    assert original["matches"]
    for fill in original["fills"]:
        date = pd.Timestamp(fill["date"])
        i = bars.index.get_loc(date)
        assert date > pd.Timestamp(fill["signal_date"])
        assert pd.Timestamp(fill["signal_date"]) == bars.index[i - 1]
        assert fill["quantity"] <= 0.1 * bars.iloc[i - 1].Volume + 1e-12
        assert fill["reference_price"] == pytest.approx(bars.iloc[i].Open)
    date = pd.Timestamp(original["fills"][0]["date"])
    changed = bars.copy()
    changed.loc[date:, "Close"] *= 1.5
    changed.loc[date:, "High"] = np.maximum(changed.loc[date:, "Close"], changed.loc[date:, "Open"]) * 1.01
    changed.loc[date:, "Volume"] *= 100
    revised = market_replay_report(changed)
    canonical = date.isoformat()
    # Today's close and completed volume cannot change today's opening fill.
    assert [f for f in original["fills"] if f["date"] <= canonical] == [
        f for f in revised["fills"] if f["date"] <= canonical
    ]
    assert [e for e in original["equity_curve"] if e["date"] < canonical] == [
        e for e in revised["equity_curve"] if e["date"] < canonical
    ]


def test_no_trades_before_warmup_or_flat_prices():
    bars = synthetic_replay_fixture()
    for col in ("Open", "High", "Low", "Close"):
        bars[col] = 100.0
    result = market_replay_report(bars, fee_bps=0)
    assert result["matches"]
    assert result["fill_count"] == 0
    assert result["final_equity"] == 10_000
    assert result["synthetic"]["fill_count"] > 0
    assert market_replay_report(bars.iloc[:2])["matches"]


def test_compare_detects_first_accounting_and_timing_divergences(tmp_path):
    path = write_market_replay_fixture(synthetic_replay_fixture(), tmp_path / "fixture")
    events = json.loads(path.read_text())["events"]
    observed = deepcopy(events)
    first_fill = next(i for i, event in enumerate(observed) if event["event"] == "fill")
    observed[first_fill]["quantity"] += 0.1
    observed[-1]["cash"] = -1
    result = reconcile_market_events(events, observed)
    assert result["matches"] is False
    assert result["first_divergence"]["event_index"] == first_fill
    assert result["first_divergence"]["field"] == "quantity"
    assert "sizing" in result["first_divergence"]["reason"]
    observed[first_fill]["signal_date"] = observed[first_fill]["date"]
    result = reconcile_market_events(events, observed)
    assert result["first_divergence"]["field"] == "signal_date"
    truncated = reconcile_market_events(events, events[:-1])
    assert truncated["first_divergence"]["reason"] == "Missing or extra event"
    assert reconcile_market_events(events, events)["matches"]
    with pytest.raises(ValueError, match="empty ledgers"):
        reconcile_market_events([], [])


def test_fixture_export_contains_canonical_expected_events_and_lean_data(tmp_path):
    bars = synthetic_replay_fixture(3)
    destination = tmp_path / "replay"
    fixture = write_market_replay_fixture(bars, destination, fee_bps=9, include_lean=True)
    payload = json.loads(fixture.read_text())
    assert payload["native_execution_verified"] is False
    assert payload["configuration"]["fee_bps"] == 9
    assert payload["events"][0]["date"] == bars.index[0].isoformat()
    imported = pd.read_csv(destination / "bars.csv", parse_dates=["Date"], index_col="Date")
    pd.testing.assert_frame_equal(imported, bars, check_freq=False, check_dtype=False)
    with ZipFile(destination / "lean-data" / "equity" / "usa" / "daily" / "synth.zip") as archive:
        assert len(archive.read("synth.csv").splitlines()) == len(bars)
    with pytest.raises(FileExistsError):
        write_market_replay_fixture(bars, destination)
    with pytest.raises(ValueError, match="timezone-naive"):
        write_market_replay_fixture(bars.tz_localize("UTC"), tmp_path / "invalid", include_lean=True)


@pytest.mark.parametrize("transform", [
    lambda x: x.iloc[::-1],
    lambda x: x.rename(columns={"Open": "Close"}),
    lambda x: pd.concat([x.iloc[:1], x]),
    lambda x: x.assign(Low=-1.0),
    lambda x: x.assign(Close=float("nan")),
])
def test_invalid_bars_are_not_silently_cleaned(transform):
    with pytest.raises(ValueError):
        market_replay_report(transform(synthetic_replay_fixture()))


@pytest.mark.parametrize("fee_bps", [-1, 101, float("nan"), True])
def test_invalid_fees(fee_bps):
    with pytest.raises(ValueError, match="fee_bps"):
        market_replay_report(synthetic_replay_fixture(), fee_bps=fee_bps)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        synthetic_replay_fixture(seed)


def test_real_optional_nautilus_native_fixture():
    pytest.importorskip("nautilus_trader")
    from synthmarket.integrations.replay import run_native_nautilus_fixture

    result = run_native_nautilus_fixture(seed=42)
    assert result["native_run_completed"] is True
    assert result["native_iterations"] == 192
    assert result["native_orders"] > 0
    assert result["reference"]["bars"] == result["native"]["bars"] == 96
    assert result["native"]["fills"] > 0
    assert result["native_parity_verified"] is False
    # Distinct native quote precision and equity lot sizes are disclosed.
    assert result["comparison"]["first_divergence"]["field"] == "close"
    assert result["fill_comparison"]["first_divergence"]["field"] == "quantity"
    assert all(
        fill["quantity"].is_integer()
        for fill in result["native_events"] if fill["event"] == "fill"
    )
    assert sum(event["event"] == "mark" for event in result["native_events"]) == 96
    json.dumps(result, allow_nan=False)
