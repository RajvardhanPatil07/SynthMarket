"""Bounded CSV quality inspection before pandas can rename or discard fields.

Calendar checks are explicit civil-date schedules, not exchange calendars.
Receipt-time checks use supplied timestamps, not independently verified records.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator

MAX_CSV_BYTES = 512_000
MAX_ROWS = 2_000
_EXAMPLES = 20
_OHLCV = {"open", "high", "low", "close", "volume"}
_EVENT = {"date", "timestamp", "datetime", "event_at", "event_time", "event_timestamp"}
_RECEIPT = {"received_at", "receipt_at", "receipt_time", "received_time", "receipt_timestamp", "available_at"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)


def _reader(csv_text: str) -> Iterator[list[str]]:
    if not isinstance(csv_text, str):
        raise ValueError("CSV must contain text.")
    if len(csv_text.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the 512 KB workspace limit.")
    if not csv_text.strip():
        raise ValueError("Provide nonempty CSV text.")
    return csv.reader(io.StringIO(csv_text.removeprefix("\ufeff"), newline=""), strict=True)


def _header_errors(raw: list[str], *, allow_receipt: bool) -> tuple[list[str], dict[str, Any]]:
    normalized = [name.strip().casefold() for name in raw]
    exact = [name for name, count in Counter(raw).items() if count > 1]
    duplicates = [name for name, count in Counter(normalized).items() if count > 1]
    errors = []
    if len(raw) < 2:
        errors.append("CSV must contain a timestamp and at least one value column.")
    if any(not name for name in normalized):
        errors.append("Column names must be nonempty after trimming whitespace.")
    if duplicates:
        errors.append("Duplicate column names are not allowed (ignoring case and surrounding whitespace).")
    if not normalized or normalized[0] not in (_EVENT if allow_receipt else {"date", "timestamp", "datetime"}):
        errors.append("First CSV column must identify the event date/time.")
    receipts = [i for i, name in enumerate(normalized) if name in _RECEIPT]
    if len(receipts) > 1:
        errors.append("Provide at most one receipt/availability timestamp column.")
    if receipts and not allow_receipt:
        errors.append("Receipt-time history must be resolved as-of before use as a market-price CSV.")
    values = {name for i, name in enumerate(normalized) if i != 0 and i not in receipts}
    if values & _EVENT:
        errors.append("Multiple event timestamp columns are ambiguous; provide exactly one.")
    if _OHLCV <= values:
        schema = "ohlcv"
        if values - _OHLCV:
            errors.append("OHLCV with extra value columns is ambiguous; use exactly OHLCV or aligned close columns.")
    elif values & (_OHLCV - {"close"}):
        schema = "incomplete_ohlcv"
        errors.append("Incomplete OHLCV schema; provide all five fields or aligned asset close columns.")
    else:
        schema = "aligned_closes"
    if not 1 <= len(values) <= 6:
        errors.append("Provide one to six market value columns.")
    return errors, {
        "raw": raw, "normalized": normalized, "exact_duplicates": exact,
        "normalized_duplicates": duplicates, "schema": schema, "receipt_indices": receipts,
    }


def validate_csv_header(csv_text: str) -> list[str]:
    """Reject ambiguity before pandas parsing; return trimmed raw headers."""
    try:
        raw = next(_reader(csv_text), [])
    except csv.Error as exc:
        raise ValueError("Malformed CSV header.") from exc
    errors, _ = _header_errors(raw, allow_receipt=False)
    if errors:
        raise ValueError(" ".join(errors))
    return [name.strip() for name in raw]


def _timestamp(value: str) -> tuple[datetime, str, str | None]:
    """Accept unambiguous ISO dates or datetimes with <= us precision."""
    s = value.strip()
    if _DATE.fullmatch(s):
        return datetime.combine(date.fromisoformat(s), datetime.min.time()), "date", None
    if not _TIME.fullmatch(s):
        raise ValueError("Use an ISO date or datetime.")
    # Normalize accepted basic offsets and short fractions for Python 3.10,
    # whose fromisoformat implementation accepts fewer ISO forms than 3.11.
    s = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", s)
    s = re.sub(r"\.(\d{1,6})(?=Z|[+-]|$)", lambda m: "." + m.group(1).ljust(6, "0"), s)
    parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed, "naive_datetime", None
    return parsed.astimezone(timezone.utc), "aware_datetime", str(parsed.utcoffset())


def _coverage(
    timestamps: list[datetime], kinds: set[str], calendar: str | None, warnings: list[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "calendar": calendar, "verified": False, "expected_sessions": None,
        "missing_count": None, "missing_examples": [], "off_calendar_count": None, "off_calendar_examples": [],
    }
    if calendar is None:
        warnings.append("No calendar supplied; session completeness is unknown.")
        return result
    if not isinstance(calendar, str) or calendar not in {"weekdays", "24/7"}:
        warnings.append("Calendar unverified; supported schedules are weekdays and 24/7, not exchange calendars.")
        return result
    if kinds != {"date"} or not timestamps:
        warnings.append("Civil-date completeness requires valid date-only event labels, not intraday timestamps.")
        return result
    start, end = min(timestamps).date(), max(timestamps).date()
    days = (end - start).days + 1
    if days > 36_600:
        warnings.append("Calendar range exceeds the bounded inspection limit.")
        return result
    actual = {stamp.date() for stamp in timestamps}
    expected = {
        start + timedelta(days=i) for i in range(days)
        if calendar == "24/7" or (start + timedelta(days=i)).weekday() < 5
    }
    missing, off = sorted(expected - actual), sorted(actual - expected)
    result.update(
        verified=True, expected_sessions=len(expected),
        missing_count=len(missing), missing_examples=[x.isoformat() for x in missing[:_EXAMPLES]],
        off_calendar_count=len(off), off_calendar_examples=[x.isoformat() for x in off[:_EXAMPLES]],
        scope="Between observed endpoints only; civil-date schedule, not exchange holiday/closure verification.",
    )
    if missing:
        warnings.append(f"{len(missing)} missing date labels for the selected civil-date schedule.")
    if off:
        warnings.append(f"{len(off)} observed dates outside the selected civil-date schedule.")
    return result


def _finish(result: dict[str, Any]) -> dict[str, Any]:
    result["status"] = "error" if result["errors"] else "warning" if result["warnings"] else "pass"
    return result


def inspect_csv_quality(
    csv_text: str, *, calendar: str | None = None, as_of: str | None = None
) -> dict[str, Any]:
    """Audit a CSV without silently filling gaps or selecting revisions.

    A receipt-time audit requires timezone-aware event/receipt times. Rows
    received after as_of are unavailable at that cutoff. This report does not
    construct a revised-price panel. Row examples are data record numbers.
    """
    result: dict[str, Any] = {
        "status": "error", "errors": [], "warnings": [], "rows": 0, "columns": [],
        "schema": None, "header": {}, "timestamps": {}, "values": {}, "coverage": {},
        "point_in_time": {
            "as_of": as_of, "receipt_column": None, "received_by_cutoff": None,
            "received_after_cutoff": None, "unknown_availability": None, "verified": False,
        },
        "provenance": {
            "source": "user-supplied CSV; provider not verified", "adjustment": "unknown",
            "license": "unknown", "input_sha256": None,
        },
    }
    errors: list[str] = result["errors"]
    warnings: list[str] = result["warnings"]
    warnings.append("Price adjustment, provider provenance and data rights cannot be inferred from this CSV.")
    try:
        reader = _reader(csv_text)
        raw = next(reader, [])
        result["provenance"]["input_sha256"] = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
        header_errors, header = _header_errors(raw, allow_receipt=True)
        errors.extend(header_errors)
        result.update(columns=raw, schema=header["schema"], header=header)
        if header_errors:
            return _finish(result)
        records = []
        blank_count = 0
        for row in reader:
            if not row or all(not value.strip() for value in row):
                blank_count += 1
                continue
            records.append(row)
            if len(records) > MAX_ROWS:
                errors.append(f"CSV exceeds the {MAX_ROWS}-row workspace limit; no partial audit is reported.")
                return _finish(result)
        if blank_count:
            warnings.append(f"{blank_count} blank records were excluded from the audit.")
    except (csv.Error, ValueError, UnicodeError) as exc:
        errors.append(str(exc) if isinstance(exc, ValueError) else "Malformed CSV.")
        return _finish(result)

    result["rows"] = len(records)
    if not records:
        errors.append("CSV has no market observations.")
        return _finish(result)
    if len(records) < 160:
        warnings.append("Fewer than 160 observations; below the current research workspace minimum.")

    normalized: list[str] = header["normalized"]
    receipts: list[int] = header["receipt_indices"]
    receipt = receipts[0] if receipts else None
    point = result["point_in_time"]
    point["receipt_column"] = raw[receipt] if receipt is not None else None
    cutoff = None
    if as_of is not None:
        try:
            cutoff, kind, _ = _timestamp(as_of)
            if kind != "aware_datetime":
                raise ValueError("Timezone required.")
            point["as_of"] = cutoff.isoformat()
        except (ValueError, OverflowError, AttributeError, TypeError):
            errors.append("as_of must be an ISO datetime with an explicit timezone.")
            cutoff = None

    events: list[datetime] = []
    event_kinds: set[str] = set()
    event_offsets: set[str] = set()
    receipt_offsets: set[str] = set()
    bad_width: list[int] = []
    bad_event: list[int] = []
    bad_receipt: list[int] = []
    receipt_before: list[int] = []
    bad_values: list[int] = []
    bad_bars: list[int] = []
    receipt_times: list[datetime] = []
    available = unavailable = 0
    is_ohlcv = header["schema"] == "ohlcv"
    for i, row in enumerate(records, 1):
        if len(row) != len(raw):
            bad_width.append(i)
            continue
        event: datetime | None
        event_kind: str | None
        try:
            event, event_kind, offset = _timestamp(row[0])
            events.append(event)
            event_kinds.add(event_kind)
            if offset is not None:
                event_offsets.add(offset)
        except (ValueError, OverflowError):
            event, event_kind = None, None
            bad_event.append(i)
        if receipt is not None:
            try:
                received, rkind, roffset = _timestamp(row[receipt])
                if rkind != "aware_datetime" or event_kind != "aware_datetime" or event is None:
                    raise ValueError("Both timestamps must be timezone-aware.")
                if roffset is not None:
                    receipt_offsets.add(roffset)
                receipt_times.append(received)
                if received < event:
                    receipt_before.append(i)
                elif cutoff is not None:
                    if received <= cutoff:
                        available += 1
                    else:
                        unavailable += 1
            except (ValueError, OverflowError):
                bad_receipt.append(i)
        numeric = {}
        try:
            for j, item in enumerate(row):
                if j == 0 or j == receipt:
                    continue
                value = float(item)
                name = normalized[j]
                if not math.isfinite(value) or value < 0 or (value == 0 and not (is_ohlcv and name == "volume")):
                    raise ValueError("Non-finite or invalid price/volume.")
                numeric[name] = value
        except (ValueError, OverflowError):
            bad_values.append(i)
            continue
        if is_ohlcv and (
            numeric["high"] < max(numeric["open"], numeric["low"], numeric["close"])
            or numeric["low"] > min(numeric["open"], numeric["high"], numeric["close"])
        ):
            bad_bars.append(i)

    examples = (
        ("malformed_record", bad_width, "row widths do not match the header"),
        ("invalid_event", bad_event, "invalid event timestamps (use unambiguous ISO dates/datetimes)"),
        ("invalid_receipt", bad_receipt, "invalid receipt timestamps (event and receipt require explicit timezones)"),
        ("receipt_before_event", receipt_before, "receipt timestamps preceding event timestamps"),
        ("invalid_value", bad_values, "rows with invalid market values (finite positive prices, nonnegative volume)"),
        ("invalid_ohlcv", bad_bars, "rows with inconsistent high/low/open/close values"),
    )
    counts = {}
    for name, indices, description in examples:
        counts[name] = {"count": len(indices), "row_examples": indices[:_EXAMPLES]}
        if indices:
            errors.append(f"{len(indices)} {description}.")

    has_duplicates = out_of_order = False
    start = end = None
    compatible = len(event_kinds) <= 1
    if not compatible:
        errors.append("Event timestamps mix date-only, timezone-aware and/or naive datetime forms.")
    if events and compatible:
        has_duplicates = len(set(events)) != len(events)
        out_of_order = any(a > b for a, b in zip(events[:-1], events[1:], strict=True))
        start, end = min(events).isoformat(), max(events).isoformat()
        if has_duplicates:
            errors.append("Duplicate event timestamps; resolve revisions explicitly before modeling.")
        if out_of_order:
            errors.append("Event timestamps must be chronological; inspection does not reorder them.")
    if len(event_offsets) > 1 or len(receipt_offsets) > 1:
        warnings.append("Multiple offsets observed. Aware times normalized to UTC; exchange zone unknown.")
    if event_kinds == {"naive_datetime"}:
        warnings.append("Timezone-naive datetime labels do not establish market-time availability.")
    result["timestamps"] = {
        "kinds": sorted(event_kinds), "utc_offsets": sorted(event_offsets),
        "receipt_utc_offsets": sorted(receipt_offsets), "start": start, "end": end,
        "duplicates": has_duplicates, "out_of_order": out_of_order, "invalid_event": counts["invalid_event"],
    }
    result["values"] = counts
    if bad_width or bad_event or not compatible:
        result["coverage"] = _coverage([], set(), calendar, warnings)
    else:
        result["coverage"] = _coverage(events, event_kinds, calendar, warnings)
    if receipt is None:
        warnings.append("No receipt/availability column: point-in-time availability is unknown.")
        point["unknown_availability"] = len(records)
    else:
        point.update(
            receipt_out_of_order=any(a > b for a, b in zip(receipt_times[:-1], receipt_times[1:], strict=True)),
            unknown_availability=(len(records) - available - unavailable) if cutoff is not None else len(records),
            received_by_cutoff=available if cutoff is not None else None,
            received_after_cutoff=unavailable if cutoff is not None else None,
            verified=cutoff is not None and not errors,
            scope="Receipt-time consistency of supplied rows only; original provider availability is not certified.",
        )
        if cutoff is None:
            warnings.append("No valid as_of cutoff: receipt timestamps inspected, eligibility unknown.")
        if unavailable:
            warnings.append(f"{unavailable} observations arrived after the cutoff and were not available as-of.")
        if point["receipt_out_of_order"]:
            warnings.append("Receipt order differs from event order; replay by receipt time, not by event time.")
    return _finish(result)
