"""Check the actual local HTTP handler with isolated state and no market calls."""

import threading
import time
from http.server import ThreadingHTTPServer

import httpx
import pytest

from synthmarket.research import fixture_preview
from synthmarket.storage import SynthMarketStore
from synthmarket.web import JobManager, make_handler


@pytest.fixture
def workspace(tmp_path):
    manager = JobManager(tmp_path / "jobs", SynthMarketStore(tmp_path / "store.db"))
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(manager)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                yield client
        finally:
            server.shutdown()
            thread.join()


def test_local_entry_points_and_fixture(workspace):
    assert 'id="runForm"' in workspace.get("/").text
    assert 'id="researchWorkspace"' in workspace.get("/research").text
    path = "/api/research/fixture"
    response = workspace.get(path)
    assert response.json() == [list(pair) for pair in fixture_preview()]
    head = workspace.head(path)
    assert head.content == b""
    assert int(head.headers["content-length"]) == len(response.content)


@pytest.mark.parametrize("path", ["/api/research/scenario", "/api/run", "/api/compare"])
def test_bad_payload_returns_a_recoverable_client_error(workspace, path):
    response = workspace.post(path, json=["unexpected"])
    assert response.status_code == 400
    assert "JSON object" in response.json()["error"]
    assert workspace.get("/api/health").json()["ok"]


def test_local_neural_job_persists_downloadable_research(workspace, monkeypatch):
    from synthmarket.research import sample_market

    monkeypatch.setattr("synthmarket.web.fetch_yfinance_ohlcv", lambda _: sample_market())
    response = workspace.post("/api/run", json={
        "ticker": "DEMO", "epochs": 1, "window_size": 8, "hidden_dim": 8,
        "n_paths": 2, "length": 20, "batch_size": 32,
    })
    assert response.status_code == 202
    job_id = response.json()["job"]["job_id"]
    deadline = time.monotonic() + 90
    while True:
        job = workspace.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] not in {"queued", "running"}:
            break
        assert time.monotonic() < deadline, job["stage"]
        time.sleep(0.1)
    assert job["status"] == "succeeded", job["message"]
    assert job["params"]["generation_mode"] == "single_asset"
    saved = workspace.get("/api/runs").json()["runs"][0]
    assert saved["run_id"] == job_id
    assert saved["backtest_json"]["aggregate"] == job["backtest"]["aggregate"]
    manifest = workspace.get(f"/api/files/{job_id}/experiment_manifest").json()
    assert manifest["parameters"]["test_fingerprint"] != manifest["parameters"]["train_fingerprint"]
    for key in ("execution_csv", "execution_fills", "synthetic_csv"):
        csv = workspace.get(f"/api/files/{job_id}/{key}")
        assert csv.status_code == 200 and csv.content
        assert csv.headers["content-type"].startswith("text/csv")
