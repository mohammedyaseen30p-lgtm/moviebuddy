"""Phase 7 & 9: Lightweight FastAPI server for Render 512 MB RAM free tier."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.app.pipeline import MovieBuddyPipeline

ROOT = Path(__file__).resolve().parent.parent.parent
UI_DIR = ROOT / "ui"
INDEX_HTML = UI_DIR / "index.html"
DEFAULT_CATALOG_PATH = ROOT / "data" / "catalog.db"

_pipeline: MovieBuddyPipeline | None = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> MovieBuddyPipeline:
    """Lazily create and reuse the singleton MovieBuddyPipeline on first request."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = MovieBuddyPipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load env config only at startup so uvicorn binds 0.0.0.0:$PORT immediately."""
    load_dotenv()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    yield


app = FastAPI(
    title="Movie Buddy",
    description="Vibe-based movie and series finder for India",
    version="1.0.0",
    lifespan=lifespan,
)

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


class ChatRequest(BaseModel):
    """Request body for /api/chat."""

    query: str = Field(..., description="Natural-language movie/series vibe query")


def _count_catalog_titles() -> int:
    catalog_path = Path(os.getenv("CATALOG_PATH", str(DEFAULT_CATALOG_PATH)))
    if not catalog_path.is_absolute():
        catalog_path = ROOT / catalog_path
    if not catalog_path.exists():
        return 0
    conn = sqlite3.connect(catalog_path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM titles").fetchone()[0])
    finally:
        conn.close()


@app.get("/", response_class=HTMLResponse)
def serve_index() -> FileResponse:
    """Serve the single-page Movie Buddy UI immediately."""
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Lightweight health check that does not force FastEmbed model loading."""
    pipeline_ready = _pipeline is not None
    embedding_loaded = bool(_pipeline is not None and _pipeline.retriever.is_embedder_loaded())
    return {
        "status": "ok",
        "titles_indexed": _count_catalog_titles(),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        "session_mode": os.getenv("SESSION_MODE", "stateless"),
        "pipeline_ready": pipeline_ready,
        "embedding_loaded": embedding_loaded,
    }


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Run Phases 4-6 end-to-end (loading embeddings lazily on first request)."""
    t0 = time.perf_counter()
    top_k = int(os.getenv("TOP_K_RESULTS", "5"))
    pipeline = get_pipeline()
    result = pipeline.ask(request.query, top_k=top_k)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "status": result.status,
        "message": result.message,
        "cards": [asdict(card) for card in result.cards],
        "relaxation_suggestions": result.relaxation_suggestions,
        "guardrail_flags": result.guardrail_flags,
        "model_used": result.model_used,
        "used_fallback": result.used_fallback,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.app.server:app", host="0.0.0.0", port=port, workers=1)
