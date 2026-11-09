"""FastAPI service for default-risk scoring and recovery recommendations."""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from bank_recovery import __version__
from bank_recovery.config import (
    CLASSIFICATION_DESCRIPTIONS,
    CLASSIFICATION_THRESHOLDS,
    COLLATERALS,
    MODEL_PATH,
    PROVISION_RATES,
    SECTORS,
    setup_logging,
)
from bank_recovery.model import BankRecoveryModel
from bank_recovery.schemas import (
    BatchPredictionInput,
    BatchPredictionOutput,
    ClientInput,
    HealthResponse,
    PredictionOutput,
)

setup_logging()
logger = logging.getLogger("bank_recovery.api")

API_KEY = os.getenv("API_KEY")  # auth is disabled when unset (local demo)
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))

state: dict[str, BankRecoveryModel | None] = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        model = BankRecoveryModel.load(MODEL_PATH)
        state["model"] = model
        logger.info("Model %s loaded from %s", model.metadata.get("model_version"), MODEL_PATH)
    except FileNotFoundError:
        logger.error("Model file %s not found; run `make train`", MODEL_PATH)
    except Exception:
        logger.exception("Could not load model from %s", MODEL_PATH)
    yield
    state["model"] = None


app = FastAPI(
    title="Bank Recovery API",
    description="Default-risk scoring and BCEAO-compliant recovery recommendations for retail loans.",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


# ── Middleware: request logging + per-client rate limit ──────────────────
_requests: defaultdict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def log_and_rate_limit(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    if request.url.path.startswith("/predict") and RATE_LIMIT_PER_MINUTE > 0:
        window = _requests[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= RATE_LIMIT_PER_MINUTE:
            return JSONResponse({"detail": "Rate limit exceeded"}, status_code=status.HTTP_429_TOO_MANY_REQUESTS)
        window.append(now)

    response = await call_next(request)
    logger.info(
        "%s %s %d %.1fms client=%s",
        request.method,
        request.url.path,
        response.status_code,
        (time.monotonic() - now) * 1000,
        client,
    )
    return response


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")


def get_model() -> BankRecoveryModel:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded")
    return model


# ── Endpoints ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root() -> dict[str, str]:
    return {"message": "Bank Recovery API is running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health(response: Response) -> HealthResponse:
    model = state["model"]
    if model is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="healthy" if model else "model_not_loaded",
        model_loaded=model is not None,
        model_version=model.metadata.get("model_version") if model else None,
        api_version=__version__,
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
    )


@app.get("/model/info", tags=["Health"])
async def model_info(model: BankRecoveryModel = Depends(get_model)) -> dict[str, Any]:
    return {k: v for k, v in model.metadata.items() if k != "reference_profile"}


def _score(clients: list[ClientInput], model: BankRecoveryModel) -> list[dict[str, Any]]:
    df = pd.DataFrame([c.model_dump() for c in clients])
    try:
        return model.predict_recovery(df)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Prediction failed") from exc


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"], dependencies=[Depends(require_api_key)])
async def predict(client: ClientInput, model: BankRecoveryModel = Depends(get_model)) -> dict[str, Any]:
    return _score([client], model)[0]


@app.post(
    "/predict/batch", response_model=BatchPredictionOutput, tags=["Prediction"], dependencies=[Depends(require_api_key)]
)
async def predict_batch(batch: BatchPredictionInput, model: BankRecoveryModel = Depends(get_model)) -> dict[str, Any]:
    results = _score(batch.clients, model)
    return {
        "client_count": len(results),
        "flagged_count": sum(r["flagged_for_action"] for r in results),
        "predictions": results,
    }


@app.get("/classifications", tags=["Reference"])
async def classifications() -> dict[str, Any]:
    def days(bounds: tuple[float, float]) -> str:
        lo, hi = bounds
        return f">{int(lo) - 1} days" if hi == float("inf") else f"{int(lo)}-{int(hi)} days"

    return {
        "classifications": {
            name: {
                "days_overdue": days(bounds),
                "provision_rate": f"{PROVISION_RATES[name]:.0%}",
                "description": CLASSIFICATION_DESCRIPTIONS[name],
            }
            for name, bounds in CLASSIFICATION_THRESHOLDS.items()
        }
    }


@app.get("/sectors", tags=["Reference"])
async def sectors() -> dict[str, list[str]]:
    return {"sectors": SECTORS}


@app.get("/collaterals", tags=["Reference"])
async def collaterals() -> dict[str, list[str]]:
    return {"collaterals": COLLATERALS}


def main() -> None:
    import uvicorn

    uvicorn.run("bank_recovery.api:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
