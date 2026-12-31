"""Optional FastAPI service layer for hosted SynthMarket deployments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .models.registry import get_model, list_models
from .research import STATISTICAL_MODELS, run_research

API_VERSION = "0.3.0"
MAX_PATHS = 100
MAX_HORIZON = 2520

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - optional dependency
    FastAPI = None  # type: ignore[assignment,misc]
    HTTPException = None  # type: ignore[assignment,misc]
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment,misc]


if FastAPI is not None:

    class GenerateRequest(BaseModel):
        """Validated request for statistical-baseline path generation."""

        close: list[float] = Field(min_length=31, max_length=2000)
        model: str = "block-bootstrap"
        n_paths: int = Field(default=10, ge=1, le=MAX_PATHS)
        horizon: int = Field(default=252, ge=2, le=MAX_HORIZON)
        seed: int | None = Field(default=None, ge=0, le=2**32 - 1)

else:
    GenerateRequest = None  # type: ignore[assignment,misc]


def create_app() -> Any:
    """Create the HTTP API application."""
    if FastAPI is None or GenerateRequest is None:
        raise ImportError("Install the API extra with: pip install 'synthmarket[api]'")

    application = FastAPI(title="SynthMarket API", version=API_VERSION)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "synthmarket", "version": API_VERSION}

    @application.get("/models")
    def models() -> dict[str, list[dict[str, Any]]]:
        return {"models": [{**entry, "hosted_generation": entry["name"] in STATISTICAL_MODELS}
                           for entry in list_models()]}

    @application.post("/generate")
    def generate(request: GenerateRequest) -> dict[str, Any]:
        if request.model not in STATISTICAL_MODELS:
            detail = f"Unknown or unsupported model '{request.model}'."
            raise HTTPException(status_code=404, detail=detail)
        if request.n_paths * request.horizon > 100_000:
            raise HTTPException(status_code=422, detail="Requested paths exceed the hosted output limit.")
        close = np.asarray(request.close, dtype=float)
        if not np.isfinite(close).all() or np.any(close <= 0.0):
            raise HTTPException(status_code=422, detail="close must contain finite positive prices.")
        returns = np.diff(np.log(close))
        model = get_model(request.model)
        model.fit(returns.reshape(1, -1, 1))
        generated = model.generate(
            request.n_paths,
            request.horizon,
            seed=request.seed,
        )[:, :, 0]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            prices = np.exp(np.log(close[-1]) + np.cumsum(generated, axis=1))
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise HTTPException(status_code=422, detail="Generated prices exceed the numerical range.")
        return {
            "model": request.model,
            "n_paths": request.n_paths,
            "horizon": request.horizon,
            "seed": request.seed,
            "paths": prices.tolist(),
        }

    @application.post("/api/research/{tool}")
    def research(tool: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return run_research(tool, payload)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    static_dir = Path(__file__).with_name("static")
    application.mount("/static", StaticFiles(directory=static_dir), name="static")

    @application.get("/", include_in_schema=False)
    @application.get("/research", include_in_schema=False)
    def workspace() -> FileResponse:
        return FileResponse(static_dir / "research.html")

    return application


app = create_app() if FastAPI is not None else None
