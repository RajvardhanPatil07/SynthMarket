# Research data quality and immutable local experiments

## Inspect before modeling

The CSV quality audit is independent of pandas parsing so duplicate headers cannot
be quietly auto-renamed. It reports structural ambiguity, date/time consistency,
row widths, finite positive prices, nonnegative volume, and OHLC integrity. The
strict header validator rejects duplicate names even when they differ only by case
or surrounding spaces, incomplete OHLCV, and OHLCV mixed with extra asset columns.

```python
from synthmarket.data.quality import inspect_csv_quality, validate_csv_header

csv_text = "Date,AssetA,AssetB\n2026-01-05,100,80\n2026-01-07,102,81\n"
audit = inspect_csv_quality(csv_text, calendar="weekdays")
print(audit["coverage"])
# January 6 is missing according to the Monday–Friday civil schedule.
print(audit["warnings"])
validate_csv_header(csv_text)
```

- "weekdays" means Monday through Friday; "24/7" means every civil date. Missing
  dates are reported between the minimum and maximum provided date labels,
  not requested-but-unobserved boundaries.
- Exchange identifiers such as XNYS are **not verified calendars** by this
  module. A weekday gap may be a legitimate holiday. Do not silently fill it.
  For intraday datetimes, the civil-date completeness check is unavailable.
- Naive and timezone-aware values must not be mixed. Date-only session labels,
  naive datetimes, and aware datetimes are distinct input conventions. Aware
  timestamps are normalized to UTC. Multiple offsets are reported rather than
  assumed wrong (they may reflect daylight saving time).
- Provider provenance, adjustment status, and data rights stay unknown unless
  explicitly established elsewhere. The input text hash is an identity check,
  not a certificate of authenticity.
- The inspection has the same 512 KB / 2,000-observation workspace bounds.
  Short histories can be inspected but fewer than 160 rows cannot run the
  existing hosted price-based research workflow. The report is not a data
  imputation or corporate action adjustment engine.

## Receipt-time audit

For information that arrives after a market event, supply an ISO datetime with
an explicit offset for both the event and receipt time, and a timezone-aware
as-of cutoff:

```python
from synthmarket.data.quality import inspect_csv_quality

receipt_history = (
    "event_at,received_at,Close\n"
    "2026-01-05T15:00:00Z,2026-01-05T15:01:00Z,100\n"
    "2026-01-05T15:05:00Z,2026-01-05T15:09:00Z,99\n"
)
audit = inspect_csv_quality(receipt_history, as_of="2026-01-05T15:05:00Z")
assert audit["point_in_time"]["received_by_cutoff"] == 1
assert audit["point_in_time"]["received_after_cutoff"] == 1
```

Only the first observation had reached the caller by that cutoff. Receipt-time
consistency is not independent confirmation that a data vendor actually
published the value then. Duplicate event-time revisions are flagged for
explicit resolution; receipt order differing from event order is disclosed.
The ordinary market-price CSV reader must not accept receipt timestamps as
price columns or filter them silently. A full provider-specific revision
resolver and verified exchange holiday calendar are separate integrations.

## Durable experiment storage

Browser session reports and stateless hosted responses do not constitute durable
server-side storage. Use the local JSON-only store on a private persistent
filesystem. The input dataset can be retained separately in the existing
DatasetCatalog, with its provider terms and exact fingerprint.

```python
from synthmarket.experiments.store import ExperimentStore
from synthmarket.research import run_research

store = ExperimentStore("artifacts/experiments")
first = run_research("scenario", {"seed": 42})
saved = store.save(first, artifacts={"review-notes": {"status": "baseline"}})
id_a = saved["experiment_id"]

second = run_research("scenario", {"seed": 43})
id_b = store.save(second, parent_ids=[id_a])["experiment_id"]
print(store.compare([id_a, id_b]))
print(store.replay_config(id_a))
print(store.list())
```

- Each record contains the original completed report, its exact experiment
  manifest, lineage IDs and named finite-JSON artifacts (no pickle or file-path
  loading). The report tool and dataset identity must match the manifest.
- A same-directory atomic no-overwrite publication prevents competing writers
  from replacing a completed record. Re-saving byte-equivalent canonical JSON
  with identical lineage is idempotent; conflicting content raises. Staged
  files are ignored by listing.
- Reads verify report and artifact hashes, the full record checksum, manifest
  configuration hash, and run identity. These checks detect corruption, not
  malicious modification by an actor who can rewrite both payload and hash.
- Comparison aligns common numerical scalar result paths (JSON Pointers), not
  raw paths or historical time series. Deltas are omitted for different tools
  or dataset fingerprints. Different parameters, horizons or units can make
  a same-tool comparison scientifically inappropriate; inspect configs first.
- Replay metadata exposes recorded seed, parameters, dataset version and
  fingerprint, code revision, package environment and lineage. It does not
  fetch data, reconstruct a request from arbitrary results, or guarantee
  identical numbers across platforms. Keep the matching dataset and code
  version for a genuine rerun.
- Do not store API keys, credentials, raw proprietary data or private account
  information. Obvious credential-key fields are rejected, but arbitrary free
  text must still be sanitized by the caller. The exported record is not
  automatically safe to publish. The filesystem requires a trusted private
  location supporting hard links and atomic no-overwrite publication, not a
  public bucket, a shared untrusted directory, or an ephemeral serverless mount.

## Design references

- [Vibe-Trading historical-data gateway](https://github.com/HKUDS/Vibe-Trading/blob/main/agent/src/data_gateway/README.md)
  distinguishes known boundary gaps, sampling and calendar verification.
- [ArcticDB](https://github.com/man-group/ArcticDB) demonstrates time-travel
  versioning, but production licensing differs from SynthMarket's MIT license;
  this implementation instead uses the existing catalog and standard library.
- [OpenBB Platform](https://github.com/openbq-org/OpenBB) is a provider layer,
  not a guarantee that any linked market dataset can be redistributed.
- [QuantMind](https://github.com/LLMQuant/quant-mind) motivates timestamped,
  reproducible, independently traceable research evidence.
