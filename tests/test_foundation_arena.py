import json

import numpy as np
import pytest

from synthmarket.evaluation.foundation import (
    ForecastProvenance,
    evaluate_external_forecaster,
    foundation_arena,
    marginal_scores,
    path_scores,
)
from synthmarket.research import sample_market


def test_foundation_scores_and_deterministic_baseline():
    observed = np.zeros((3, 1))
    paths = np.zeros((4, 3, 1))
    assert path_scores(paths, observed)["crps"] == 0
    assert path_scores(paths, observed)["energy_score"] == 0
    assert marginal_scores(np.zeros((3, 3, 1)), observed)["interval_90_coverage"] == 1
    with pytest.raises(ValueError, match="noncrossing"):
        marginal_scores(np.array([1, 0, 2])[:, None, None] * np.ones((3, 3, 1)), observed)
    data = sample_market()[["Close"]]
    first = foundation_arena(data, horizon=10, n_paths=5)
    assert first == foundation_arena(data, horizon=10, n_paths=5)
    assert len(first["models"]) == 2
    assert all(row["status"] == "local-only" for row in first["external"])
    json.dumps(first, allow_nan=False)


def test_external_quantile_contract_checks_cutoff_and_context():
    data = sample_market()[["Close"]]
    seen = []

    def fake(context, dates, draws, seed):
        assert context.index[-1] < dates[0]
        seen.append(context.index[-1])
        return np.zeros((3, len(dates), context.shape[1]))

    provenance = ForecastProvenance("contract-fixture-not-real-weights", "123456", "2019-01-01",
                                    "synthetic contract fixture", "MIT")
    result = evaluate_external_forecaster(data, fake, provenance, kind="quantiles", n_paths=5)
    assert len(seen) == result["origins"]
    assert "crps" not in result["metrics"]
    with pytest.raises(ValueError, match="cutoff"):
        evaluate_external_forecaster(
            data, fake, ForecastProvenance("fixture", "123", "2025-01-01", "fixture", "MIT"),
            kind="quantiles",
        )
