"""Check the actual local HTTP handler with isolated state and no market calls."""

import threading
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
