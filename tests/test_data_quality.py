"""CSV audit tests intentionally use tiny synthetic data."""

import pytest

from synthmarket.data.quality import inspect_csv_quality, validate_csv_header


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("Date,Asset,Asset\n2023-01-02,1,2\n", "Duplicate"),
        ("Date,Asset, asset \n2023-01-02,1,2\n", "Duplicate"),
        ("Date,Open,High,Low,Close,Volume,Extra\n2023-01-02,1,2,1,1,1,2\n", "extra value"),
        ("Date,Close,Volume\n2023-01-03,2,10\n", "Incomplete"),
        ("Date,Close,\n2023-01-03,2,1\n", "nonempty"),
        ('Date,"Asset\n', "Malformed"),
        ("Date,received_at,Close\n2023-01-02,2023-01-02,1\n", "Receipt-time"),
    ],
)
def test_validate_raw_header_rejects_ambiguity(csv_text, message):
    with pytest.raises(ValueError, match=message):
        validate_csv_header(csv_text)


def test_exact_and_normalized_duplicate_evidence():
    report = inspect_csv_quality("Date,X,X, x \n2023-01-02,1,2,3\n")
    assert report["status"] == "error"
    assert report["header"]["exact_duplicates"] == ["X"]
    assert report["header"]["normalized_duplicates"] == ["x"]


def test_bom_quoted_asset_and_case_valid():
    assert validate_csv_header('\ufeffDate,"BRK B"," FX,USD "\r\n2023-01-02,1,2\r\n') == [
        "Date", "BRK B", "FX,USD",
    ]


def test_civil_date_calendar_gap_and_off_calendar():
    text = "Date,Close\n2023-01-02,1\n2023-01-04,2\n2023-01-07,3\n"
    report = inspect_csv_quality(text, calendar="weekdays")
    coverage = report["coverage"]
    assert coverage["verified"]
    assert coverage["expected_sessions"] == 5
    assert coverage["missing_examples"] == ["2023-01-03", "2023-01-05", "2023-01-06"]
    assert coverage["off_calendar_examples"] == ["2023-01-07"]
    assert report["provenance"]["adjustment"] == "unknown"
    assert report["point_in_time"]["unknown_availability"] == 3
    assert not inspect_csv_quality(text, calendar="XNYS")["coverage"]["verified"]


def test_calendar_24_7_and_intraday_not_claimed_complete():
    daily = inspect_csv_quality("Date,Close\n2023-01-06,1\n2023-01-08,2\n", calendar="24/7")
    assert daily["coverage"]["missing_examples"] == ["2023-01-07"]
    intraday = inspect_csv_quality(
        "Timestamp,Close\n2023-01-06T12:00:00Z,1\n2023-01-07T12:00:00Z,2\n", calendar="weekdays",
    )
    assert not intraday["coverage"]["verified"]


def test_mixed_timestamp_semantics_and_values():
    report = inspect_csv_quality(
        "Date,Open,High,Low,Close,Volume\n"
        "2023-01-02,2,1,1,2,0\n"
        "2023-01-03T00:00:00Z,1,2,1,2,1\n"
        "2023-01-04,1,2,1,nan,1\n"
        "2023-01-05,1,2\n"
        "1/6/23,1,2,1,2,1\n"
    )
    assert report["status"] == "error"
    assert report["values"]["invalid_ohlcv"]["row_examples"] == [1]
    assert report["values"]["invalid_value"]["row_examples"] == [3]
    assert report["values"]["malformed_record"]["row_examples"] == [4]
    assert report["values"]["invalid_event"]["row_examples"] == [5]
    assert any("mix" in error for error in report["errors"])


def test_utc_normalization_duplicate_and_order():
    report = inspect_csv_quality(
        "Timestamp,Close\n2023-01-02T13:00:00Z,1\n"
        "2023-01-02T08:00:00-05:00,2\n2023-01-02T12:30:00Z,3\n"
    )
    assert report["timestamps"]["duplicates"]
    assert report["timestamps"]["out_of_order"]
    assert len(report["timestamps"]["utc_offsets"]) == 2


def test_receipt_cutoff_including_exact_boundary():
    rows = (
        "event_at,received_at,Close\n"
        "2023-01-02T12:00:00Z,2023-01-02T12:01:00Z,10\n"
        "2023-01-02T12:02:00Z,2023-01-02T12:03:00Z,11\n"
        "2023-01-02T12:04:00Z,2023-01-02T12:06:00Z,12\n"
    )
    report = inspect_csv_quality(rows, as_of="2023-01-02T12:03:00Z")
    assert report["point_in_time"]["verified"]
    assert report["point_in_time"]["received_by_cutoff"] == 2
    assert report["point_in_time"]["received_after_cutoff"] == 1
    assert report["point_in_time"]["unknown_availability"] == 0
    assert not inspect_csv_quality(rows)["point_in_time"]["verified"]
    assert inspect_csv_quality(rows, as_of="2023-01-02")["status"] == "error"


def test_receipt_temporal_integrity_and_unknown_receipts():
    result = inspect_csv_quality(
        "event_at,received_at,Close\n"
        "2023-01-02T10:00:00Z,2023-01-02T11:00:00Z,10\n"
        "2023-01-02T10:30:00Z,2023-01-02T10:15:00Z,11\n"
        "2023-01-02T10:40:00Z,,12\n",
        as_of="2023-01-02T12:00:00Z",
    )
    assert not result["point_in_time"]["verified"]
    assert result["point_in_time"]["receipt_out_of_order"]
    assert result["point_in_time"]["unknown_availability"] == 2
    assert result["values"]["receipt_before_event"]["count"] == 1
    assert result["values"]["invalid_receipt"]["count"] == 1


def test_inspection_limits_and_malformed_csv():
    assert inspect_csv_quality("Date,A\n" + "2023-01-02,1\n" * 2001)["status"] == "error"
    assert inspect_csv_quality("Date,A\n" + "1" * 512_000)["status"] == "error"
    assert inspect_csv_quality('Date,"X\n')["status"] == "error"
    assert inspect_csv_quality("  ")["status"] == "error"


def test_basic_offset_and_fraction_normalize_consistently():
    report = inspect_csv_quality(
        "Timestamp,Close\n2023-01-02T13:00:00.1Z,1\n2023-01-02T18:30:00.100000+0530,2\n"
    )
    assert report["timestamps"]["duplicates"]
    assert report["values"]["invalid_event"]["count"] == 0
