"""FastAPI application entry point: ``uvicorn app.main:app``."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db
from app.routes import router
from layers.risk_engine import load_model

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    load_model()  # once at startup; None -> Phase 0 stub scoring
    yield


app = FastAPI(
    title="TrustLens API",
    version="0.0.1",
    description="Phishing & quishing risk estimates. Phase 1: real Layer 2 + model v0.",
    lifespan=lifespan,
)
app.include_router(router)
