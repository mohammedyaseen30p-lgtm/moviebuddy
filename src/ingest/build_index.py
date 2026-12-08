"""Phase 3: Embed chunks with FastEmbed (BAAI/bge-small-en-v1.5) and persist to ChromaDB & SQLite."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.json"
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma"
DEFAULT_CATALOG_PATH = ROOT / "data" / "catalog.db"
DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "movie_buddy_titles"


def build_sqlite_catalog(chunks: list[dict[str, Any]], catalog_path: Path) -> dict[str, int]:
    """Persist display payloads and Where-to-watch rows in a compact SQLite DB."""
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = catalog_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except PermissionError:
            pass

    if catalog_path.exists():
        catalog_path.unlink()

    conn = sqlite3.connect(catalog_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE titles (
                title_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                original_title TEXT,
                type TEXT NOT NULL,
                language TEXT,
                industry TEXT,
                release_year INTEGER,
                runtime_min INTEGER,
                seasons INTEGER,
                certification_in TEXT NOT NULL,
                intensity TEXT,
                free_to_watch INTEGER NOT NULL,
                rating REAL,
                popularity REAL,
                display_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE where_to_watch (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title_id TEXT NOT NULL,
                platform TEXT,
                platform_group TEXT,
                access_type TEXT,
                region TEXT,
                as_of TEXT
            )
            """
        )
        cur.execute("CREATE INDEX idx_titles_title ON titles(title)")
        cur.execute("CREATE INDEX idx_wtw_title_id ON where_to_watch(title_id)")
        cur.execute("CREATE INDEX idx_wtw_platform_group ON where_to_watch(platform_group)")

        title_rows = []
        watch_rows = []
        for chunk in chunks:
            d = chunk["display"]
            title_rows.append(
                (
                    d["title_id"],
                    d["title"],
                    d.get("original_title"),
                    d["type"],
                    d.get("language"),
                    d.get("industry"),
                    d.get("release_year"),
                    d.get("runtime_min"),
                    d.get("seasons"),
                    d.get("certification_in", "Unknown"),
                    d.get("intensity"),
                    1 if d.get("free_to_watch") else 0,
                    d.get("rating"),
                    d.get("popularity"),
                    json.dumps(d, ensure_ascii=False),
                )
            )
            for w in d.get("where_to_watch", []):
                watch_rows.append(
                    (
                        d["title_id"],
                        w.get("platform"),
                        w.get("platform_group"),
                        w.get("access_type"),
                        w.get("region"),
                        w.get("as_of"),
                    )
                )

        cur.executemany(
            """
            INSERT INTO titles (
                title_id, title, original_title, type, language, industry,
                release_year, runtime_min, seasons, certification_in,
                intensity, free_to_watch, rating, popularity, display_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            title_rows,
        )
        cur.executemany(
            """
            INSERT INTO where_to_watch (
                title_id, platform, platform_group, access_type, region, as_of
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            watch_rows,
        )
        conn.commit()
    finally:
        conn.close()

    return {"titles_rows": len(title_rows), "where_to_watch_rows": len(watch_rows)}


def build_chroma_index(
    chunks: list[dict[str, Any]],
    chroma_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    upsert_batch_size: int = 500,
) -> dict[str, Any]:
    """Embed all chunks with FastEmbed ONNX and upsert idempotently into ChromaDB."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    embedder = TextEmbedding(model_name=model_name)

    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    embeddings = [vec.tolist() for vec in embedder.embed(texts, batch_size=batch_size)]
    embed_seconds = round(time.perf_counter() - t0, 2)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), upsert_batch_size):
        end = start + upsert_batch_size
        batch = chunks[start:end]
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings[start:end],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

    dim = len(embeddings[0]) if embeddings else 0
    return {
        "collection_name": COLLECTION_NAME,
        "vector_count": collection.count(),
        "embedding_dim": dim,
        "embed_seconds": embed_seconds,
    }


def run_phase3_index(
    chunks_path: Path | None = None,
    chroma_dir: Path | None = None,
    catalog_path: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run full Phase 3 offline indexing (ChromaDB + SQLite catalog)."""
    load_dotenv()

    resolved_chunks = chunks_path or DEFAULT_CHUNKS_PATH
    resolved_chroma = chroma_dir or Path(os.getenv("CHROMA_DIR", str(DEFAULT_CHROMA_DIR)))
    if not resolved_chroma.is_absolute():
        resolved_chroma = ROOT / resolved_chroma

    resolved_catalog = catalog_path or Path(
        os.getenv("CATALOG_PATH", str(DEFAULT_CATALOG_PATH))
    )
    if not resolved_catalog.is_absolute():
        resolved_catalog = ROOT / resolved_catalog

    resolved_model = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME)

    chunks = json.loads(resolved_chunks.read_text(encoding="utf-8"))
    chroma_stats = build_chroma_index(chunks, resolved_chroma, model_name=resolved_model)
    sqlite_stats = build_sqlite_catalog(chunks, resolved_catalog)

    return {
        "model": resolved_model,
        "chroma_dir": str(resolved_chroma.relative_to(ROOT))
        if resolved_chroma.is_relative_to(ROOT)
        else str(resolved_chroma),
        "catalog_path": str(resolved_catalog.relative_to(ROOT))
        if resolved_catalog.is_relative_to(ROOT)
        else str(resolved_catalog),
        **chroma_stats,
        **sqlite_stats,
    }


if __name__ == "__main__":
    stats = run_phase3_index()
    print(json.dumps(stats, indent=2))
