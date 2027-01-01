import pytest

try:
    from fastapi.testclient import TestClient

    from synthmarket.api import create_app
except ImportError:
    pytest.skip("FastAPI test dependencies are not installed", allow_module_level=True)


def test_health_models_and_generation() -> None:
    client = TestClient(create_app())
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["version"] == "0.3.0"

    models = client.get("/models")
    assert models.status_code == 200
    assert {entry["name"] for entry in models.json()["models"]} >= {"block-bootstrap", "garch"}

    response = client.post(
        "/generate",
        json={
            "close": [100 + index * 0.1 for index in range(80)],
            "model": "garch",
            "n_paths": 2,
            "horizon": 30,
            "seed": 7,
        },
    )
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert len(paths) == 2
    assert all(len(path) == 30 for path in paths)
    assert all(price > 0 for path in paths for price in path)


def test_unknown_model_returns_404() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/generate",
        json={
            "close": [100 + index * 0.1 for index in range(40)],
            "model": "missing",
            "n_paths": 1,
            "horizon": 2,
        },
    )
    assert response.status_code == 404


def test_asgi_entrypoint_serves_atlas_without_local_job_routes():
    from app import app

    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200 and "SynthMarket Atlas" in root.text
    assert client.get("/research").content == root.content
    assert client.get("/api/research/fixture").json()[0] == ["2020-01-01", 100.0]
    assert client.post("/api/run", json={}).status_code == 404
    assert client.get("/api/jobs/1").status_code == 404
    response = client.post("/api/research/scenario", json={"seed": 7, "horizon": 12, "n_paths": 10})
    assert response.status_code == 200
    report = response.json()
    assert report["experiment"]["seed"] == 7
    assert len(report["result"]["equity_fan"]["p50"]) == 13
