"""Local experiment persistence, lineage, replay and corruption tests."""

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from synthmarket.data.versioning import build_manifest
from synthmarket.experiments.manifest import ExperimentManifest
from synthmarket.experiments.store import ExperimentStore


def report(run_id, *, seed=42, value=.2, model="scenario", offset=0):
    frame = pd.DataFrame({"Close": [100 + offset, 101 + offset]})
    dataset = build_manifest(frame, dataset_id="fixture", version="v1", source="simulated")
    meta = ExperimentManifest.from_dataset(
        dataset, model=model, seed=seed, parameters={"horizon": 20, "n_paths": 50},
        experiment_id=run_id, git_commit="a" * 40,
    )
    return {
        "tool": model, "dataset": dataset.to_dict(), "experiment": meta.to_dict(),
        "result": {"max_drawdown": {"median": value}, "equity": [1., 1.1], "flag": True},
    }


def test_immutable_roundtrip_lineage_replay_and_compare(tmp_path):
    store = ExperimentStore(tmp_path / "runs")
    first = report("run-a")
    child = report("run-b", seed=43, value=.3)
    saved = store.save(first, artifacts={"metrics": {"foo": 2}, "notes": ["fixture only"]})
    assert store.load("run-a") == saved
    assert store.save(first, artifacts={"notes": ["fixture only"], "metrics": {"foo": 2}}) == saved
    store.save(child, parent_ids=["run-a"])
    assert [x["experiment_id"] for x in store.list()] == ["run-a", "run-b"]
    assert store.load("run-b")["parent_ids"] == ["run-a"]
    replay = store.replay_config("run-b")
    assert replay["seed"] == 43 and replay["model"] == "scenario"
    assert replay["parameters"] == {"horizon": 20, "n_paths": 50}
    assert replay["config_hash"] == child["experiment"]["config_hash"]
    assert replay["dataset"]["fingerprint"] == child["dataset"]["fingerprint"]
    assert replay["git_commit"] == "a" * 40
    comparison = store.compare(["run-a", "run-b"])
    assert comparison["comparable"]
    assert comparison["metrics"][0]["path"] == "/max_drawdown/median"
    assert comparison["metrics"][0]["values"] == [.2, .3]
    assert comparison["metrics"][0]["delta_from_first"] == pytest.approx([0., .1])
    assert len(comparison["metrics"]) == 1
    assert not list((tmp_path / "runs").glob("*.tmp"))


def test_compare_mismatched_dataset_or_tool_never_reports_deltas(tmp_path):
    store = ExperimentStore(tmp_path)
    store.save(report("a"))
    store.save(report("b", value=.3, offset=10))
    store.save(report("c", model="reverse", value=.2))
    for other in ("b", "c"):
        comparison = store.compare(["a", other])
        assert not comparison["comparable"]
        assert comparison["metrics"][0]["delta_from_first"] is None


def test_conflicting_repeat_and_invalid_lineage(tmp_path):
    store = ExperimentStore(tmp_path)
    first = report("a")
    store.save(first)
    with pytest.raises(FileExistsError):
        store.save(first, artifacts={"new": {"test": 2}})
    with pytest.raises(FileNotFoundError):
        store.save(report("b"), parent_ids=["missing"])
    with pytest.raises(ValueError, match="lineage"):
        store.save(report("b"), parent_ids=["a", "a"])
    with pytest.raises(ValueError, match="lineage"):
        store.save(first, parent_ids=["a"])
    with pytest.raises(ValueError):
        store.compare(["a", "a"])
    assert len(store.list()) == 1


@pytest.mark.parametrize("unsafe", ["../foreign", "/tmp/foreign", "..", "space id", "a/b", "a\\b"])
def test_unsafe_identifiers(tmp_path, unsafe):
    store = ExperimentStore(tmp_path / "runs")
    with pytest.raises(ValueError, match="safe"):
        store.save(report(unsafe))
    with pytest.raises(ValueError, match="safe"):
        store.load(unsafe)
    with pytest.raises(ValueError, match="safe"):
        store.save(report("a"), artifacts={unsafe: {"value": 1}})


def test_strict_json_and_sensitive_key_rejection(tmp_path):
    store = ExperimentStore(tmp_path)
    for value in (float("nan"), float("inf"), b"content", object(), {2: "not a string"}):
        with pytest.raises(ValueError):
            store.save(report("a"), artifacts={"blob": value})
    with pytest.raises(ValueError, match="Credential"):
        store.save(report("a"), artifacts={"private": {"api_key": "not-real"}})
    assert not store.list()


def test_manifest_mismatches_rejected(tmp_path):
    store = ExperimentStore(tmp_path)
    bad = report("a")
    bad["dataset"]["version"] = "different"
    with pytest.raises(ValueError, match="Dataset identity"):
        store.save(bad)
    bad = report("a")
    bad["experiment"]["parameters"]["horizon"] = 500
    with pytest.raises(ValueError, match="configuration hash"):
        store.save(bad)
    assert store.list() == []


def test_corruption_and_duplicate_key_rejected(tmp_path):
    store = ExperimentStore(tmp_path)
    store.save(report("a"), artifacts={"proof": [1, 2, 3]})
    path = tmp_path / "a.json"
    record = json.loads(path.read_text())
    record["artifacts"]["proof"][0] = 5
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        store.load("a")
    with pytest.raises(ValueError, match="checksum"):
        store.list()
    path.write_text('{"experiment_id":"a","experiment_id":"b"}')
    with pytest.raises(ValueError, match="Duplicate"):
        store.load("a")


def test_refuses_symlink(tmp_path):
    store = ExperimentStore(tmp_path / "runs")
    store.root.mkdir()
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}")
    path = store.root / "a.json"
    try:
        path.symlink_to(elsewhere)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not supported in this environment.")
    with pytest.raises(ValueError, match="regular file"):
        store.load("a")
    with pytest.raises(ValueError, match="regular file"):
        store.save(report("a"))
    assert elsewhere.read_text() == "{}"


def test_concurrent_publish_never_overwrites(tmp_path):
    store = ExperimentStore(tmp_path)
    first = report("race")

    def publish(value):
        try:
            store.save(first, artifacts={"test": value})
            return "saved"
        except FileExistsError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(publish, [1, 2]))
    assert sorted(statuses) == ["conflict", "saved"]
    assert store.load("race")["artifacts"]["test"] in (1, 2)
