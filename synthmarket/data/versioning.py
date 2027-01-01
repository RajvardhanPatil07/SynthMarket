"""Reproducible dataset manifests and order-sensitive fingerprints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

import pandas as pd


@dataclass(frozen=True)
class DatasetManifest:
    """Metadata describing exactly what an experiment trained on.

    Provenance fields are assertions supplied by the caller, not a certification
    that a vendor permits collection, reuse, or redistribution.
    """

    dataset_id: str
    version: str
    source: str
    fingerprint: str
    rows: int
    columns: tuple[str, ...]
    start: Optional[str] = None
    end: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parameters: Mapping[str, Any] = field(default_factory=dict)
    retrieved_at: Optional[str] = None
    calendar: Optional[str] = None
    adjustment: Optional[str] = None
    license: Optional[str] = None
    timezone: Optional[str] = None
    dtypes: tuple[str, ...] = ()
    fingerprint_schema: str = "pandas-ordered-v2"
    pandas_version: str = field(default_factory=lambda: pd.__version__)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["columns"] = list(self.columns)
        result["dtypes"] = list(self.dtypes)
        result["parameters"] = dict(self.parameters)
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DatasetManifest:
        fields = dict(value)
        fields["columns"] = tuple(fields["columns"])
        fields["dtypes"] = tuple(fields.get("dtypes", ()))
        return cls(**fields)


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    """Hash values, schema, and ordered time/column axes (not just a row bag).

    Pandas' hashing algorithm is not guaranteed identical across library
    versions; the manifest records the pandas and fingerprint schema versions.
    """

    schema = json.dumps(
        {
            "schema": "pandas-ordered-v2",
            "columns": list(frame.columns),
            "column_names": list(frame.columns.names),
            "column_dtype": str(frame.columns.dtype),
            "dtypes": [str(dtype) for dtype in frame.dtypes],
            "index_names": list(frame.index.names),
            "index_dtypes": [str(frame.index.get_level_values(i).dtype) for i in range(frame.index.nlevels)],
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    payload = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="<u8").tobytes()
    return hashlib.sha256(schema + payload).hexdigest()


def build_manifest(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    version: str,
    source: str,
    parameters: Optional[Mapping[str, Any]] = None,
    retrieved_at: Optional[str] = None,
    calendar: Optional[str] = None,
    adjustment: Optional[str] = None,
    license: Optional[str] = None,
) -> DatasetManifest:
    """Build a manifest from the exact ordered DataFrame used by an experiment."""

    start = end = None
    if len(frame.index):
        try:
            start = str(frame.index.min())
            end = str(frame.index.max())
        except TypeError:
            pass
    tz = getattr(frame.index, "tz", None)
    return DatasetManifest(
        dataset_id=dataset_id,
        version=version,
        source=source,
        fingerprint=dataframe_fingerprint(frame),
        rows=len(frame),
        columns=tuple(str(column) for column in frame.columns),
        start=start,
        end=end,
        parameters=dict(parameters or {}),
        retrieved_at=retrieved_at,
        calendar=calendar,
        adjustment=adjustment,
        license=license,
        timezone=None if tz is None else str(tz),
        dtypes=tuple(str(dtype) for dtype in frame.dtypes),
    )
