import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.db import init_db
from app.routes.benchmarks import router as benchmarks_router
from app.routes.moderation import router as moderation_router
from app.routes.triage import router as triage_router

_BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(_BACKEND_DIR / ".env")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="VaaniGuard AI Moderation API",
    version="0.3.0",
    description="Context-aware multilingual multimodal moderation API and Trust & Safety backend.",
    lifespan=lifespan,
)

origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(moderation_router)
app.include_router(triage_router)
app.include_router(benchmarks_router)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "vaaniguard-api",
        "active_track": "en-IN, hi-EN, bn-EN, ta-EN",
        "modalities": ["text", "image", "audio", "video"],
    }
