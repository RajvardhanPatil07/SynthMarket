"""Hosted integration: actual v0.4 research calculations and strict response contracts."""

import json

import pytest
from fastapi.testclient import TestClient

from synthmarket.api import create_app
from synthmarket.research import read_research_data, sample_market, sample_portfolio


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.mark.parametrize("tool,demo,required", [
    ("quality", "market", "coverage"),
    ("portfolio", "portfolio", "portfolio"),
    ("dynamic", "portfolio", "calibration"),
    ("factors", "portfolio", "candidates"),
    ("foundation", "market", "models"),
    ("replay", "market", "engine_checks"),
])
def test_quant_lab_workspace(client, tool, demo, required):
    response = client.post(f"/api/research/{tool}", json={"demo": demo})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tool"] == tool
    assert required in body["result"]
    assert body["experiment"]["parameters"]["demo"] == demo
    assert "simulated" in body["source"]
    json.dumps(body, allow_nan=False)


def test_blind_two_stage_guard(client):
    params = {"models": ["block-bootstrap", "stationary-bootstrap"], "n_paths": 5, "evaluate_final": False}
    select = client.post("/api/research/blind", json=params)
    assert select.status_code == 200, select.text
    result = select.json()["result"]
    assert result["final"]["status"] == "not_run"
    params.update(
        evaluate_final=True, expected_selected=result["selected"],
        expected_selection_manifest_sha256=result["protocol"]["selection_manifest_sha256"],
    )
    reveal = client.post("/api/research/blind", json=params)
    assert reveal.status_code == 200, reveal.text
    assert reveal.json()["result"]["final"]["model"] == result["selected"]
    params["expected_selection_manifest_sha256"] = "wrong"
    assert client.post("/api/research/blind", json=params).status_code == 422


def test_quality_blocks_invalid_input_and_reports_raw_errors(client):
    sample = sample_market().reset_index()
    extra = sample.assign(Extra=sample.Close).to_csv(index=False)
    with pytest.raises(ValueError, match="extra"):
        read_research_data(extra)
    dupe = sample[["Date", "Open", "Close"]].copy()
    dupe.columns = ["Date", "Asset", "Asset"]
    csv = dupe.to_csv(index=False)
    quality = client.post("/api/research/quality", json={"csv": csv})
    assert quality.status_code == 200
    assert quality.json()["result"]["errors"]
    assert client.post("/api/research/scenario", json={"csv": csv}).status_code == 422


def test_named_portfolio_weights_reach_both_apis(client):
    weights = [0.7, 0.2, 0.1]
    portfolio = client.post("/api/research/portfolio", json={
        "demo": "portfolio", "weights": weights,
    }).json()
    assert list(portfolio["result"]["weights"].values()) == pytest.approx(weights)
    assert portfolio["result"]["portfolio"]["es_reconciliation_error"] < 1e-9
    scenario = client.post("/api/research/scenario", json={"demo": "portfolio", "weights": weights}).json()
    assert scenario["result"]["weights"] == pytest.approx(weights)
    assert client.post("/api/research/scenario", json={"demo": "portfolio", "weights": [0.9, 0.1]}).status_code == 422
    assert client.post("/api/research/replay", json={"csv": sample_portfolio().to_csv()}).status_code == 422
