"""Immutable local, JSON-only experiment reports and artifact lineage.

The caller controls a durable private directory. This is not a serverless
database or a remotely authenticated record; checksums detect corruption, not
an attacker able to rewrite both record and checksum. Never save credentials,
raw proprietary datasets or secrets in experiment reports.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .manifest import ExperimentManifest

_MAX_RECORD_BYTES = 32 * 1024 * 1024
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SECRET_KEYS = {
    "password", "passwd", "secret", "clientsecret", "authorization", "apikey",
    "accesstoken", "refreshtoken", "privatekey", "credentials", "credential", "cookie",
}


def _name(value: str, label: str = "Experiment ID") -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value) or ".." in value:
        raise ValueError(f"{label} must be a safe, nonempty identifier of at most 128 characters.")
    return value


def _check_json(value: Any, depth: int = 0) -> None:
    if depth > 100:
        raise ValueError("Experiment JSON has excessive nesting.")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("Experiment JSON object keys must be strings.")
            compact = re.sub(r"[^a-z0-9]", "", key.casefold())
            if compact in _SECRET_KEYS:
                raise ValueError("Credential fields are not allowed in stored experiment reports/artifacts.")
            _check_json(child, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_json(child, depth + 1)
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise ValueError("Experiment reports/artifacts must contain finite JSON values only.")


def _canonical(value: Any) -> bytes:
    _check_json(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in stored experiment JSON.")
        result[key] = value
    return result


def _nonfinite(_: str) -> Any:
    raise ValueError("Non-finite value in stored experiment JSON.")


def _manifest(report: dict[str, Any]) -> ExperimentManifest:
    if not isinstance(report, dict) or not all(
        isinstance(report.get(key), dict) for key in ("experiment", "dataset", "result")
    ):
        raise ValueError("Report must contain experiment, dataset and result objects.")
    try:
        meta = ExperimentManifest.from_dict(report["experiment"])
        _name(meta.experiment_id)
        dataset = report["dataset"]
        if not (
            report["experiment"].get("config_hash") == meta.config_hash
            and isinstance(meta.dataset_fingerprint, str)
            and _SHA256.fullmatch(meta.dataset_fingerprint)
            and dataset.get("dataset_id") == meta.dataset_id
            and dataset.get("version") == meta.dataset_version
            and dataset.get("fingerprint") == meta.dataset_fingerprint
        ):
            raise ValueError("Dataset identity or experiment configuration hash does not match report metadata.")
        if not isinstance(meta.seed, int) or isinstance(meta.seed, bool) or not 0 <= meta.seed < 2**32:
            raise ValueError("Experiment seed is invalid.")
        if not isinstance(meta.model, str) or not meta.model or not isinstance(meta.parameters, dict):
            raise ValueError("Experiment model and parameters are invalid.")
        if "tool" in report and (not isinstance(report["tool"], str) or report["tool"] != meta.model):
            raise ValueError("Report tool does not match experiment model.")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed experiment manifest.") from exc
    return meta


def _scalar_metrics(value: Any, prefix: str = "", depth: int = 0) -> dict[str, float]:
    """Finite numerical scalars in nested result objects (not time series)."""
    if not isinstance(value, dict) or depth >= 20:
        return {}
    out = {}
    for key, item in sorted(value.items()):
        pointer = prefix + "/" + key.replace("~", "~0").replace("/", "~1")
        if isinstance(item, dict):
            out.update(_scalar_metrics(item, pointer, depth + 1))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            try:
                number = float(item)
            except OverflowError:
                continue
            if math.isfinite(number):
                out[pointer] = number
        if len(out) > 500:
            return dict(sorted(out.items())[:500])
    return out


class ExperimentStore:
    """Store immutable research reports and optional JSON artifacts by run ID.

    Save is no-overwrite and idempotent for identical contents, including
    lineage. Every read verifies the top-level, report, artifact and existing
    configuration checksums. Use a private persistent directory on a filesystem
    supporting atomic same-directory hard links (ordinary Linux/macOS/NTFS).
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, experiment_id: str) -> Path:
        return self.root / f"{_name(experiment_id)}.json"

    @staticmethod
    def _verify(record: Any, experiment_id: str) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise ValueError("Stored experiment record must be an object.")
        try:
            body = {key: value for key, value in record.items() if key != "record_sha256"}
            if record["record_sha256"] != _digest(body):
                raise ValueError("Stored experiment record checksum mismatch.")
            if record["schema_version"] != 1 or record["experiment_id"] != experiment_id:
                raise ValueError("Stored experiment identity or schema mismatch.")
            meta = _manifest(record["report"])
            if meta.experiment_id != experiment_id or _digest(record["report"]) != record["report_sha256"]:
                raise ValueError("Stored experiment report checksum or identity mismatch.")
            parents = record["parent_ids"]
            if (
                not isinstance(parents, list) or experiment_id in parents
                or len(parents) != len(set(_name(p, "Parent ID") for p in parents))
            ):
                raise ValueError("Invalid stored experiment parent lineage.")
            artifacts = record["artifacts"]
            hashes = record["artifacts_sha256"]
            if not isinstance(artifacts, dict) or not isinstance(hashes, dict) or artifacts.keys() != hashes.keys():
                raise ValueError("Stored artifact inventory mismatch.")
            for name, value in artifacts.items():
                _name(name, "Artifact name")
                if _digest(value) != hashes[name]:
                    raise ValueError("Stored artifact checksum mismatch.")
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed stored experiment record.") from exc
        return record

    def save(
        self,
        report: Mapping[str, Any],
        *,
        parent_ids: Sequence[str] = (),
        artifacts: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Publish a completed report plus named JSON-only artifacts atomically.

        Parents must exist before child publication; read failures or divergent
        repeats fail rather than silently replacing evidence.
        """
        normalized = json.loads(_canonical(dict(report)))
        meta = _manifest(normalized)
        experiment_id = meta.experiment_id
        if isinstance(parent_ids, str):
            raise ValueError("parent_ids must be a sequence of distinct IDs.")
        parents = [_name(p, "Parent ID") for p in parent_ids]
        if len(parents) != len(set(parents)) or experiment_id in parents:
            raise ValueError("Experiment parent lineage must be unique and cannot include the run itself.")
        for parent in parents:
            self.load(parent)
        payloads = json.loads(_canonical(dict(artifacts or {})))
        for name in payloads:
            _name(name, "Artifact name")
        body = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "parent_ids": parents,
            "report": normalized,
            "report_sha256": _digest(normalized),
            "artifacts": payloads,
            "artifacts_sha256": {name: _digest(value) for name, value in payloads.items()},
        }
        record = {**body, "record_sha256": _digest(body)}
        raw = _canonical(record)
        if len(raw) > _MAX_RECORD_BYTES:
            raise ValueError("Experiment record exceeds 32 MiB.")
        self._verify(record, experiment_id)
        destination = self._path(experiment_id)
        self.root.mkdir(parents=True, exist_ok=True)

        def existing() -> dict[str, Any]:
            current = self.load(experiment_id)
            if current != record:
                raise FileExistsError(f"Experiment {experiment_id!r} already has different immutable contents.")
            return current

        if destination.exists() or destination.is_symlink():
            return existing()
        fd, temporary_name = tempfile.mkstemp(prefix=".experiment-", suffix=".tmp", dir=self.root)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            # No overwrite: concurrent publication either happens once or observes
            # the complete original record. No mutable index or staging path used.
            try:
                os.link(temporary, destination)
            except FileExistsError:
                return existing()
            # Persist the namespace change where directory fsync is available.
            if hasattr(os, "O_DIRECTORY"):
                directory_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            return record
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, experiment_id: str) -> dict[str, Any]:
        """Load an intact record; reject symlinks, special files and tampering."""
        path = self._path(experiment_id)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_RECORD_BYTES:
            raise ValueError("Stored experiment must be a bounded regular file.")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Stored experiment must be a regular file.")
            raw = stream.read(_MAX_RECORD_BYTES + 1)
        if len(raw) > _MAX_RECORD_BYTES:
            raise ValueError("Stored experiment exceeds 32 MiB.")
        try:
            record = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
        except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("Malformed stored experiment JSON.") from exc
        return self._verify(record, experiment_id)

    def list(self) -> list[dict[str, Any]]:
        """Return compact summaries of verified experiments, excluding staging."""
        summaries = []
        for path in self.root.glob("*.json"):
            experiment_id = path.stem
            record = self.load(experiment_id)
            meta = _manifest(record["report"])
            summaries.append({
                "experiment_id": experiment_id,
                "model": meta.model,
                "dataset_fingerprint": meta.dataset_fingerprint,
                "dataset_id": meta.dataset_id,
                "dataset_version": meta.dataset_version,
                "seed": meta.seed,
                "created_at": meta.created_at,
                "config_hash": meta.config_hash,
                "parent_ids": record["parent_ids"],
                "artifact_names": sorted(record["artifacts"]),
            })
        return sorted(summaries, key=lambda x: (x["created_at"], x["experiment_id"]))

    def replay_config(self, experiment_id: str) -> dict[str, Any]:
        """Return exact recorded parameters and dataset reference, not a live rerun."""
        record = self.load(experiment_id)
        meta = _manifest(record["report"])
        return {
            "experiment_id": experiment_id,
            "dataset": {
                "dataset_id": meta.dataset_id, "version": meta.dataset_version,
                "fingerprint": meta.dataset_fingerprint,
            },
            "model": meta.model, "seed": meta.seed, "parameters": dict(meta.parameters),
            "git_commit": meta.git_commit, "environment": dict(meta.environment),
            "config_hash": meta.config_hash, "parent_ids": record["parent_ids"],
            "note": (
                "Use the exact dataset snapshot, recorded code revision and parameters. "
                "Input data and credentials are not reconstructed by this method."
            ),
        }

    def compare(self, experiment_ids: Sequence[str]) -> dict[str, Any]:
        """Align common scalar result fields for up to 20 verified experiments.

        Only same-tool, same-dataset reports receive numerical deltas. Even
        then different horizons or settings can change metric meanings.
        """
        if isinstance(experiment_ids, str):
            raise ValueError("Provide two to twenty unique experiment IDs.")
        ids = [_name(value) for value in experiment_ids]
        if not 2 <= len(ids) <= 20 or len(ids) != len(set(ids)):
            raise ValueError("Provide two to twenty unique experiment IDs.")
        records = [self.load(value) for value in ids]
        metas = [_manifest(record["report"]) for record in records]
        comparable = all(
            meta.dataset_fingerprint == metas[0].dataset_fingerprint and meta.model == metas[0].model
            for meta in metas
        )
        scalars = [_scalar_metrics(record["report"]["result"]) for record in records]
        common = sorted(set.intersection(*(set(row) for row in scalars)))
        metrics = []
        for path in common:
            values = [row[path] for row in scalars]
            if comparable:
                differences = [value - values[0] for value in values]
                deltas: list[float | None] | None = [x if math.isfinite(x) else None for x in differences]
            else:
                deltas = None
            metrics.append({"path": path, "values": values, "delta_from_first": deltas})
        return {
            "experiment_ids": ids,
            "comparable": comparable,
            "config_hashes": [meta.config_hash for meta in metas],
            "metrics": metrics,
            "note": (
                "Common numeric result fields only; inspect configurations, horizons and units before interpreting "
                "differences. No deltas across different datasets or research tools."
            ),
        }
