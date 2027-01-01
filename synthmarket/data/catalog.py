"""An immutable, local dataset catalog for reproducible quantitative research.

The NPZ backend stores numeric financial frames losslessly without an extra
runtime dependency or pickle. Parquet is opt-in through an installed engine.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .versioning import DatasetManifest, build_manifest, dataframe_fingerprint


def _key(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Dataset ID and version must be nonempty strings.")
    # Opaque paths also prevent user-supplied IDs from escaping the catalog.
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(manifest: DatasetManifest) -> dict[str, Any]:
    data = manifest.to_dict()
    data.pop("created_at")
    data.pop("version")
    return data


def _write_npz(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    if not all(isinstance(c, str) for c in frame.columns) or not frame.columns.is_unique:
        raise ValueError("NPZ requires unique string columns; use Parquet for other schemas.")
    if frame.columns.name is not None and not isinstance(frame.columns.name, str):
        raise ValueError("NPZ requires a string or None column-axis name.")
    if frame.index.name is not None and not isinstance(frame.index.name, str):
        raise ValueError("NPZ requires a string or None index name.")
    arrays = {}
    for i, column in enumerate(frame.columns):
        data = frame[column].to_numpy()
        if data.dtype.kind not in "biuf" or str(data.dtype) != str(frame[column].dtype):
            raise ValueError("NPZ requires NumPy numeric/bool columns; use Parquet for extension dtypes.")
        arrays[f"c{i}"] = data
    index = frame.index
    schema: dict[str, Any] = {
        "columns": list(frame.columns),
        "column_name": frame.columns.name,
        "index_name": index.name,
    }
    if isinstance(index, pd.RangeIndex):
        schema.update(index_kind="range", start=index.start, stop=index.stop, step=index.step)
    elif isinstance(index, pd.DatetimeIndex):
        schema.update(
            index_kind="datetime",
            unit=index.unit,
            timezone=None if index.tz is None else str(index.tz),
            freq=index.freqstr,
        )
        arrays["index"] = index.asi8
    elif not isinstance(index, pd.MultiIndex):
        values = index.to_numpy()
        if values.dtype.kind in "biufU":
            arrays["index"] = values
        elif values.dtype.kind == "O" and all(isinstance(value, str) for value in values):
            arrays["index"] = np.asarray(values, dtype=str)
        else:
            raise ValueError("Unsupported NPZ index; use Parquet instead.")
        schema.update(index_kind="values", index_dtype=str(index.dtype))
    else:
        raise ValueError("NPZ does not support MultiIndex; use Parquet instead.")
    np.savez_compressed(path, **arrays)
    return schema


def _read_npz(path: Path, schema: Mapping[str, Any]) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as archive:
        kind = schema["index_kind"]
        if kind == "range":
            index = pd.RangeIndex(schema["start"], schema["stop"], schema["step"], name=schema["index_name"])
        elif kind == "datetime":
            index = pd.DatetimeIndex(archive["index"].view(f"datetime64[{schema['unit']}]"))
            if schema["timezone"] is not None:
                index = index.tz_localize("UTC").tz_convert(schema["timezone"])
            index = pd.DatetimeIndex(index, name=schema["index_name"], freq=schema["freq"])
        elif kind == "values":
            index = pd.Index(archive["index"], name=schema["index_name"], dtype=schema["index_dtype"])
        else:
            raise ValueError(f"Unsupported stored index kind: {kind!r}.")
        data = {column: archive[f"c{i}"] for i, column in enumerate(schema["columns"])}
        frame = pd.DataFrame(data, index=index)
        frame.columns.name = schema["column_name"]
        return frame


def _read_frame(directory: Path, record: Mapping[str, Any]) -> pd.DataFrame:
    format = record["format"]
    if format not in {"npz", "parquet"}:
        raise ValueError(f"Unsupported stored format: {format!r}.")
    path = directory / f"data.{format}"
    if _file_hash(path) != record["file_sha256"]:
        raise ValueError("Stored dataset file checksum does not match its catalog record.")
    if format == "npz":
        frame = _read_npz(path, record["schema"])
    else:
        frame = pd.read_parquet(path)
    expected = record["manifest"]["fingerprint"]
    if dataframe_fingerprint(frame) != expected:
        raise ValueError("Stored dataset fingerprint does not match its manifest.")
    return frame


class DatasetCatalog:
    """Versioned filesystem snapshots with atomic publication and verified reads.

    The root should be a durable, privately managed directory. It is not a
    database or durable cloud object store; a serverless /tmp catalog expires
    with the instance. Snapshot files are immutable through this interface.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _directory(self, dataset_id: str, version: str) -> Path:
        return self.root / _key(dataset_id) / _key(version)

    def _record(self, dataset_id: str, version: str) -> dict[str, Any]:
        record = json.loads((self._directory(dataset_id, version) / "manifest.json").read_text(encoding="utf-8"))
        manifest = record["manifest"]
        if manifest["dataset_id"] != dataset_id or manifest["version"] != version:
            raise ValueError("Dataset identity does not match its stored catalog location.")
        return record

    def save(
        self,
        frame: pd.DataFrame,
        *,
        dataset_id: str,
        source: str,
        version: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        calendar: str | None = None,
        adjustment: str | None = None,
        license: str | None = None,
        retrieved_at: str | None = None,
        format: str = "npz",
    ) -> DatasetManifest:
        """Publish an immutable snapshot; repeated identical writes are idempotent.

        If no version is given, derive it from ordered data and provenance. An
        explicitly named version cannot silently be replaced with different data
        or metadata. No external providers are contacted by this method.
        """

        if format not in {"npz", "parquet"}:
            raise ValueError("format must be 'npz' or 'parquet'.")
        _key(dataset_id)
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be nonempty.")
        if not len(frame) or not len(frame.columns):
            raise ValueError("Cannot catalog an empty dataset.")
        # Snapshot metadata must have a deterministic portable representation.
        parameters = json.loads(json.dumps(dict(parameters or {}), sort_keys=True, allow_nan=False))
        manifest = build_manifest(
            frame,
            dataset_id=dataset_id,
            version="pending",
            source=source,
            parameters=parameters,
            calendar=calendar,
            adjustment=adjustment,
            license=license,
            retrieved_at=retrieved_at,
        )
        identity = _identity(manifest)
        if version is None:
            payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
            version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        manifest = DatasetManifest.from_dict({**manifest.to_dict(), "version": version})
        destination = self._directory(dataset_id, version)

        def existing() -> DatasetManifest:
            record = self._record(dataset_id, version)
            previous = DatasetManifest.from_dict(record["manifest"])
            if _identity(previous) != identity or record["format"] != format:
                raise FileExistsError(f"Dataset {dataset_id!r} version {version!r} already exists with other metadata.")
            _read_frame(destination, record)
            return previous

        if destination.exists():
            return existing()
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=destination.parent))
        try:
            path = staging / f"data.{format}"
            if format == "npz":
                schema = _write_npz(frame, path)
            else:
                try:
                    frame.to_parquet(path, index=True)
                except ImportError as error:
                    raise RuntimeError("Parquet requires optional pyarrow or fastparquet.") from error
                schema = {}
            record = {
                "manifest": manifest.to_dict(),
                "format": format,
                "schema": schema,
                "file_sha256": _file_hash(path),
            }
            # Fail closed before publication if the format alters the dataset.
            _read_frame(staging, record)
            (staging / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
            try:
                # The final nonempty version directory cannot be overwritten by
                # a racing rename of another staged directory.
                staging.rename(destination)
            except OSError:
                if destination.exists():
                    return existing()
                raise
            return manifest
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def manifest(self, dataset_id: str, version: str) -> DatasetManifest:
        """Read recorded provenance without loading the data payload."""

        return DatasetManifest.from_dict(self._record(dataset_id, version)["manifest"])

    def load(self, dataset_id: str, version: str) -> pd.DataFrame:
        """Load one exact version and verify both file and data checksums."""

        return _read_frame(self._directory(dataset_id, version), self._record(dataset_id, version))

    def list(self, dataset_id: str | None = None) -> list[DatasetManifest]:
        """List completed versions (staging directories are ignored)."""

        if dataset_id is None:
            paths = self.root.glob("*/*/manifest.json")
        else:
            paths = (self.root / _key(dataset_id)).glob("*/manifest.json")
        manifests = []
        for path in paths:
            if path.parent.name.startswith(".staging-"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            manifest = DatasetManifest.from_dict(record["manifest"])
            if self._directory(manifest.dataset_id, manifest.version) != path.parent:
                raise ValueError("Dataset identity does not match its stored catalog location.")
            manifests.append(manifest)
        return sorted(manifests, key=lambda item: (item.dataset_id, item.created_at, item.version))
