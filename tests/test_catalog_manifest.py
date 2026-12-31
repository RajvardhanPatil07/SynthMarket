"""Immutable snapshots and experiment reproducibility tests."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthmarket.data import DatasetCatalog, DatasetManifest, build_manifest, dataframe_fingerprint
from synthmarket.experiments import ExperimentManifest, seed_everything


def _bars() -> pd.DataFrame:
    index = pd.date_range("2024-02-01", periods=4, tz="America/New_York", freq="B", name="Date")
    return pd.DataFrame(
        {
            "Close": np.array([100.12345678912345, 101.0, np.nan, 102.9315248442683]),
            "Volume": np.array([100, 200, 300, 400], dtype=np.int32),
        },
        index=index,
    )


def test_catalog_roundtrip_with_provenance(tmp_path: Path) -> None:
    frame = _bars()
    catalog = DatasetCatalog(tmp_path)
    metadata = {
        "dataset_id": "dummy/one",
        "source": "synthetic test fixture",
        "calendar": "XNYS",
        "adjustment": "split and dividend adjusted",
        "license": "CC0",
        "retrieved_at": "2024-02-08T11:00:00+00:00",
        "parameters": {"interval": "1d"},
    }
    manifest = catalog.save(frame, **metadata)
    assert manifest.calendar == "XNYS"
    assert manifest.adjustment == "split and dividend adjusted"
    assert manifest.license == "CC0"
    assert manifest.retrieved_at == metadata["retrieved_at"]
    assert manifest.timezone == "America/New_York"
    assert manifest.dtypes == ("float64", "int32")
    pd.testing.assert_frame_equal(catalog.load(manifest.dataset_id, manifest.version), frame)
    assert catalog.manifest(manifest.dataset_id, manifest.version) == manifest
    # Repeating a snapshot reuses its immutable identity and creation time.
    assert catalog.save(frame, **metadata) == manifest
    updated = catalog.save(frame, **{**metadata, "adjustment": "unadjusted"})
    assert manifest.version != updated.version
    assert len(catalog.list("dummy/one")) == 2
    assert len(catalog.list()) == 2
    assert catalog.list("not-present") == []


def test_catalog_refuses_mutating_a_named_version_and_detects_corruption(tmp_path: Path) -> None:
    catalog = DatasetCatalog(tmp_path)
    frame = _bars()
    kwargs = {"dataset_id": "../escape", "version": "../v1", "source": "fixture"}
    catalog.save(frame, **kwargs)
    altered = frame.copy()
    altered.iloc[0, 0] = 50.0
    with pytest.raises(FileExistsError):
        catalog.save(altered, **kwargs)
    with pytest.raises(FileExistsError):
        catalog.save(frame, **{**kwargs, "source": "different source"})
    pd.testing.assert_frame_equal(catalog.load("../escape", "../v1"), frame)
    data_path = next(tmp_path.glob("*/*/data.npz"))
    with data_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        catalog.load("../escape", "../v1")


def test_catalog_supports_range_index_and_optional_parquet(tmp_path: Path) -> None:
    catalog = DatasetCatalog(tmp_path)
    frame = pd.DataFrame({"returns": [0.1, -0.2]}, index=pd.RangeIndex(2, 6, 2, name="row"))
    manifest = catalog.save(frame, dataset_id="range", source="fixture")
    pd.testing.assert_frame_equal(catalog.load("range", manifest.version), frame)
    pytest.importorskip("pyarrow")
    parquet = catalog.save(frame, dataset_id="parquet", source="fixture", format="parquet")
    pd.testing.assert_frame_equal(catalog.load("parquet", parquet.version), frame)


def test_catalog_rejects_unsupported_npz_data(tmp_path: Path) -> None:
    catalog = DatasetCatalog(tmp_path)
    frame = pd.DataFrame({"text": ["untrusted object"]})
    with pytest.raises(ValueError, match="numeric/bool"):
        catalog.save(frame, dataset_id="invalid", source="fixture")
    assert not catalog.list()


def test_fingerprint_detects_axis_order_and_schema_changes() -> None:
    frame = _bars()
    result = dataframe_fingerprint(frame)
    assert result == dataframe_fingerprint(frame.copy())
    assert result != dataframe_fingerprint(frame.iloc[::-1])
    assert result != dataframe_fingerprint(frame[["Volume", "Close"]])
    assert result != dataframe_fingerprint(frame.astype({"Volume": "int64"}))
    assert result != dataframe_fingerprint(frame.rename_axis("Observation"))


def test_experiment_hash_independent_of_run_identity_and_environment() -> None:
    manifest = build_manifest(_bars(), dataset_id="dataset", version="v1", source="fixture")
    assert DatasetManifest.from_dict(json.loads(manifest.to_json())) == manifest
    first = ExperimentManifest.from_dataset(manifest, model="garch", seed=7, parameters={"z": 1, "a": [2]})
    second = ExperimentManifest.from_dataset(manifest, model="garch", seed=7, parameters={"a": [2], "z": 1})
    assert first.experiment_id != second.experiment_id
    assert first.config_hash == second.config_hash
    assert first.to_dict()["config_hash"] == first.config_hash
    assert first.environment.get("numpy") is not None
    assert ExperimentManifest.from_dict(json.loads(first.to_json())) == first
    tampered = first.to_dict()
    tampered["seed"] = 8
    with pytest.raises(ValueError, match="hash"):
        ExperimentManifest.from_dict(tampered)
    third = ExperimentManifest.from_dataset(manifest, model="garch", seed=8, parameters=first.parameters)
    assert third.config_hash != first.config_hash


def test_canonical_seeding() -> None:
    seed_everything(42)
    first = (random.random(), np.random.random())
    seed_everything(42)
    assert first == (random.random(), np.random.random())
    with pytest.raises(ValueError):
        seed_everything(-1)
