"""Phase 2: 1-Document-Per-Title Enriched Entity Chunking for Movie Buddy."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"

CHROMA_SCALAR_KEYS = (
    "title_id",
    "type",
    "language",
    "industry",
    "release_year",
    "era",
    "runtime_min",
    "length_bucket",
    "seasons",
    "episodes",
    "binge_hours",
    "certification_in",
    "intensity",
    "free_to_watch",
    "rating",
    "vote_count",
    "popularity",
)


def build_embedding_text(title_row: dict[str, Any]) -> str:
    """Build enriched embedding text for one title (excluding safety/cert fields)."""
    base_text = (title_row.get("search_text") or "").strip()
    if not base_text:
        parts: list[str] = []
        title = title_row.get("title") or ""
        year = title_row.get("release_year")
        kind = "Film" if title_row.get("type") == "Movie" else "TV series"
        lang = title_row.get("language") or ""
        header = f"{title} ({year})." if year else f"{title}."
        if lang:
            header = f"{header} {lang} {kind}."
        parts.append(header.strip())

        if title_row.get("genres"):
            parts.append(f"Genres: {', '.join(title_row['genres'])}.")
        if title_row.get("keywords"):
            parts.append(f"Keywords: {', '.join(title_row['keywords'])}.")
        if title_row.get("hook"):
            parts.append(str(title_row["hook"]).strip())
        if title_row.get("overview"):
            parts.append(str(title_row["overview"]).strip())
        base_text = " ".join(p for p in parts if p)

    enrichment_parts: list[str] = []
    if title_row.get("industry"):
        enrichment_parts.append(f"Industry: {title_row['industry']}.")
    if title_row.get("mood"):
        enrichment_parts.append(f"Mood: {', '.join(title_row['mood'])}.")
    if title_row.get("themes"):
        enrichment_parts.append(f"Themes: {', '.join(title_row['themes'])}.")
    if title_row.get("intensity"):
        enrichment_parts.append(f"Intensity: {title_row['intensity']}.")
    if title_row.get("watch_with"):
        enrichment_parts.append(f"Watch with: {', '.join(title_row['watch_with'])}.")
    if title_row.get("director_or_creator"):
        role = "Director" if title_row.get("type") == "Movie" else "Creator"
        enrichment_parts.append(f"{role}: {title_row['director_or_creator']}.")
    if title_row.get("top_cast"):
        enrichment_parts.append(f"Cast: {', '.join(title_row['top_cast']) if isinstance(title_row['top_cast'], list) else title_row['top_cast']}.")

    if enrichment_parts:
        return f"{base_text} {' '.join(enrichment_parts)}".strip()
    return base_text


def build_chroma_metadata(title_row: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Extract ChromaDB-compatible scalar metadata (no None or list values)."""
    metadata: dict[str, str | int | float | bool] = {}
    for key in CHROMA_SCALAR_KEYS:
        val = title_row.get(key)
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            if isinstance(val, str) and not val.strip():
                continue
            metadata[key] = val
    return metadata


def build_display_payload(
    title_row: dict[str, Any],
    watch_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build full display and multi-value filter payload joined with Where to watch."""
    return {
        "title_id": title_row["title_id"],
        "type": title_row.get("type"),
        "title": title_row.get("title"),
        "original_title": title_row.get("original_title"),
        "language": title_row.get("language"),
        "industry": title_row.get("industry"),
        "origin_country": title_row.get("origin_country"),
        "release_year": title_row.get("release_year"),
        "era": title_row.get("era"),
        "runtime_min": title_row.get("runtime_min"),
        "length_bucket": title_row.get("length_bucket"),
        "seasons": title_row.get("seasons"),
        "episodes": title_row.get("episodes"),
        "binge_hours": title_row.get("binge_hours"),
        "status": title_row.get("status"),
        "certification_in": title_row.get("certification_in", "Unknown"),
        "genres": title_row.get("genres", []),
        "keywords": title_row.get("keywords", []),
        "mood": title_row.get("mood", []),
        "themes": title_row.get("themes", []),
        "intensity": title_row.get("intensity"),
        "watch_with": title_row.get("watch_with", []),
        "content_notes": title_row.get("content_notes", []),
        "hook": title_row.get("hook"),
        "overview": title_row.get("overview"),
        "director_or_creator": title_row.get("director_or_creator"),
        "top_cast": title_row.get("top_cast"),
        "rating": title_row.get("rating"),
        "vote_count": title_row.get("vote_count"),
        "popularity": title_row.get("popularity"),
        "streaming_in": title_row.get("streaming_in", []),
        "free_to_watch": title_row.get("free_to_watch", False),
        "watch_page_url": title_row.get("watch_page_url"),
        "poster_url": title_row.get("poster_url"),
        "tmdb_url": title_row.get("tmdb_url"),
        "imdb_url": title_row.get("imdb_url"),
        "has_plot": title_row.get("has_plot", True),
        "data_as_of": title_row.get("data_as_of"),
        "platform_groups": sorted(
            {w["platform_group"] for w in watch_rows if w.get("platform_group")}
        ),
        "where_to_watch": [
            {
                "platform": w["platform"],
                "platform_group": w["platform_group"],
                "access_type": w["access_type"],
                "region": w["region"],
                "as_of": w["as_of"],
            }
            for w in watch_rows
        ],
    }


def create_chunks(
    titles: list[dict[str, Any]],
    where_to_watch: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create 1 enriched chunk per title_id with metadata and joined watch rows."""
    watch_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in where_to_watch:
        watch_by_id[row["title_id"]].append(row)

    chunks: list[dict[str, Any]] = []
    for title_row in titles:
        tid = title_row["title_id"]
        watch_rows = watch_by_id.get(tid, [])
        chunks.append(
            {
                "id": tid,
                "text": build_embedding_text(title_row),
                "metadata": build_chroma_metadata(title_row),
                "display": build_display_payload(title_row, watch_rows),
            }
        )
    return chunks


def run_phase2_chunking(processed_dir: Path | None = None) -> dict[str, Any]:
    """Read Phase 1 outputs, generate 3,000 chunks, and save to data/processed."""
    resolved_dir = processed_dir or DEFAULT_PROCESSED_DIR
    titles = json.loads((resolved_dir / "titles.json").read_text(encoding="utf-8"))
    where_to_watch = json.loads(
        (resolved_dir / "where_to_watch.json").read_text(encoding="utf-8")
    )

    chunks = create_chunks(titles, where_to_watch)

    (resolved_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    word_counts = [len(c["text"].split()) for c in chunks]
    char_counts = [len(c["text"]) for c in chunks]
    summary = {
        "strategy": "1-document-per-title enriched entity chunking",
        "chunk_count": len(chunks),
        "word_stats": {
            "min": min(word_counts),
            "median": median(word_counts),
            "mean": round(mean(word_counts), 1),
            "max": max(word_counts),
        },
        "char_stats": {
            "min": min(char_counts),
            "median": median(char_counts),
            "mean": round(mean(char_counts), 1),
            "max": max(char_counts),
        },
        "chunks_with_watch_options": sum(
            1 for c in chunks if c["display"]["where_to_watch"]
        ),
        "output_file": str((resolved_dir / "chunks.json").relative_to(ROOT))
        if resolved_dir.is_relative_to(ROOT)
        else str(resolved_dir / "chunks.json"),
    }
    (resolved_dir / "chunks_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = run_phase2_chunking()
    print(json.dumps(result, indent=2))
