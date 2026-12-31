import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthmarket.api import create_app
from synthmarket.research import read_research_data, run_research, sample_market


def test_research_workspace_and_all_tools():
    client = TestClient(create_app())
    assert "Quant Research Lab" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    for tool in ("benchmark", "scenario", "reverse", "execution"):
        response = client.post(f"/api/research/{tool}", json={})
        assert response.status_code == 200, response.text
        body = response.json()
        assert "simulated" in body["source"]
        assert len(body["experiment"]["config_hash"]) == 64
        assert len(body["dataset"]["fingerprint"]) == 64
        json.dumps(body, allow_nan=False)
    assert client.post("/api/research/scenario", json={"regime": "high_vol"}).status_code == 200
    assert client.post("/api/research/benchmark", json={"models": ["kronos"]}).status_code == 422
    assert client.post("/api/research/scenario", json={"n_paths": 10000}).status_code == 422


def test_provenance_effective_defaults_and_multivariate_csv():
    a = run_research("scenario", {})
    b = run_research("scenario", {"seed": 42, "horizon": 30})
    assert a["experiment"]["config_hash"] == b["experiment"]["config_hash"]
    assert a["result"] == b["result"]
    sample = sample_market()
    close = pd.DataFrame({"A": sample.Close, "B": sample.Close * 1.3}, index=sample.index)
    _, closes, source = read_research_data(close.to_csv())
    assert list(closes) == ["A", "B"]
    assert "user-supplied" in source
    with pytest.raises(ValueError, match="strictly increasing"):
        read_research_data(close.iloc[::-1].to_csv())
    with pytest.raises(ValueError, match="Execution requires"):
        run_research("execution", {"csv": close.to_csv()})


def test_api_statistical_backends_reject_unbounded_inputs():
    client = TestClient(create_app())
    for name in ("stationary-bootstrap", "student-t-garch", "gjr-garch", "regime-switching"):
        result = client.post("/generate", json={
            "close": sample_market().Close.tolist(), "model": name, "n_paths": 2, "horizon": 10, "seed": 13,
        })
        assert result.status_code == 200, result.text
        assert len(result.json()["paths"]) == 2
