"""Phase 4: Hybrid SQLite + ChromaDB retrieval engine for Movie Buddy."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding

from src.ingest.build_index import COLLECTION_NAME, DEFAULT_MODEL_NAME
from src.retrieval.query_parser import ParsedQuery, parse_query

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma"
DEFAULT_CATALOG_PATH = ROOT / "data" / "catalog.db"

FREE_ACCESS_TYPES = {"Free", "Free with ads"}
KID_SAFE_CERTS = {"U", "U/A 7+"}


@dataclass
class RetrievedPick:
    """Single retrieved title with full dataset display payload and ranking scores."""

    title_id: str
    display: dict[str, Any]
    final_score: float
    similarity_score: float
    quality_score: float


@dataclass
class RetrievalResult:
    """Complete Phase 4 retrieval response."""

    status: str  # "ok" | "no_matches" | "anchor_not_found" | "empty_query"
    parsed_query: ParsedQuery
    picks: list[RetrievedPick] = field(default_factory=list)
    total_candidates: int = 0
    anchor_title: dict[str, Any] | None = None
    relaxation_suggestions: list[dict[str, Any]] = field(default_factory=list)


def _normalize_title_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class MovieBuddyRetriever:
    """Singleton hybrid retriever backed by FastEmbed ONNX, ChromaDB, and SQLite."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        catalog_path: Path | None = None,
        model_name: str | None = None,
    ) -> None:
        load_dotenv()

        resolved_chroma = chroma_dir or Path(os.getenv("CHROMA_DIR", str(DEFAULT_CHROMA_DIR)))
        if not resolved_chroma.is_absolute():
            resolved_chroma = ROOT / resolved_chroma

        resolved_catalog = catalog_path or Path(
            os.getenv("CATALOG_PATH", str(DEFAULT_CATALOG_PATH))
        )
        if not resolved_catalog.is_absolute():
            resolved_catalog = ROOT / resolved_catalog

        resolved_model = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME)

        self.chroma_dir = resolved_chroma
        self.catalog_path = resolved_catalog
        self.model_name = resolved_model

        # Lazy-loaded on first embedding request so Render binds 0.0.0.0:$PORT immediately
        self._embedder: TextEmbedding | None = None
        self._embedder_lock = threading.Lock()

        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

        # Load lightweight metadata cache from SQLite once (~5 MB) for sub-5ms pre-filtering
        self._records: dict[str, dict[str, Any]] = {}
        self._max_log_pop = 1.0
        self._load_catalog_index()

    def is_embedder_loaded(self) -> bool:
        """Return True once FastEmbed ONNX model has been initialized."""
        return self._embedder is not None

    def _get_embedder(self) -> TextEmbedding:
        """Lazily initialize FastEmbed ONNX model on first embedding request."""
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    self._embedder = TextEmbedding(
                        model_name=self.model_name,
                        threads=1,
                        providers=["CPUExecutionProvider"],
                    )
        return self._embedder

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.catalog_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_catalog_index(self) -> None:
        """Load compact filter fields from SQLite; full display_json stays in SQLite/dict."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT title_id, display_json FROM titles"
            ).fetchall()
            max_pop = 0.0
            for row in rows:
                d = json.loads(row["display_json"])
                self._records[row["title_id"]] = d
                pop = float(d.get("popularity") or 0.0)
                if pop > max_pop:
                    max_pop = pop
            self._max_log_pop = math.log1p(max_pop) if max_pop > 0 else 1.0
        finally:
            conn.close()

    def resolve_anchor_title(self, raw_title: str) -> dict[str, Any] | None:
        """Find a matching seed title in the 3,000-title catalog."""
        target = raw_title.strip().lower()
        target_norm = _normalize_title_text(raw_title)
        if not target_norm:
            return None

        exact_matches: list[dict[str, Any]] = []
        norm_matches: list[dict[str, Any]] = []
        substring_matches: list[dict[str, Any]] = []

        for rec in self._records.values():
            t = (rec.get("title") or "").lower()
            ot = (rec.get("original_title") or "").lower()
            if t == target or ot == target:
                exact_matches.append(rec)
                continue
            t_norm = _normalize_title_text(t)
            ot_norm = _normalize_title_text(ot)
            if t_norm == target_norm or (ot_norm and ot_norm == target_norm):
                norm_matches.append(rec)
                continue
            if target_norm in t_norm or (ot_norm and target_norm in ot_norm):
                substring_matches.append(rec)

        for bucket in (exact_matches, norm_matches, substring_matches):
            if bucket:
                bucket.sort(
                    key=lambda r: (float(r.get("vote_count") or 0), float(r.get("popularity") or 0)),
                    reverse=True,
                )
                return bucket[0]
        return None

    def _matches_filters(
        self,
        rec: dict[str, Any],
        pq: ParsedQuery,
        exclude_id: str | None = None,
    ) -> bool:
        """Deterministically evaluate all structured & safety constraints on one title."""
        if exclude_id and rec["title_id"] == exclude_id:
            return False

        if pq.title_type and rec.get("type") != pq.title_type:
            return False

        if pq.languages and rec.get("language") not in pq.languages:
            return False

        if pq.era and rec.get("era") != pq.era:
            return False

        year = rec.get("release_year")
        if pq.year_min is not None and (year is None or year < pq.year_min):
            return False
        if pq.year_max is not None and (year is None or year > pq.year_max):
            return False

        runtime = rec.get("runtime_min")
        if pq.max_runtime_min is not None and (runtime is None or runtime > pq.max_runtime_min):
            return False
        if pq.min_runtime_min is not None and (runtime is None or runtime < pq.min_runtime_min):
            return False

        seasons = rec.get("seasons")
        if pq.max_seasons is not None and (seasons is None or seasons > pq.max_seasons):
            return False

        binge_hours = rec.get("binge_hours")
        if pq.max_binge_hours is not None and (binge_hours is None or binge_hours > pq.max_binge_hours):
            return False

        if pq.intensity and rec.get("intensity") != pq.intensity:
            return False

        cert = rec.get("certification_in") or "Unknown"
        if pq.kid_safe:
            # Unknown certificates are NEVER treated as kid/family safe.
            if cert not in KID_SAFE_CERTS:
                return False
        if pq.certifications and cert not in pq.certifications:
            return False

        if pq.avoid_content_notes:
            notes = set(rec.get("content_notes") or [])
            if notes.intersection(pq.avoid_content_notes):
                return False

        if pq.watch_with:
            ww = set(rec.get("watch_with") or [])
            if "Anyone" not in ww and not ww.intersection(pq.watch_with):
                return False

        watch_rows = rec.get("where_to_watch") or []
        if pq.platforms and pq.free_to_watch:
            # Same platform_group must have Free or Free with ads access_type
            has_free_on_platform = any(
                w.get("platform_group") in pq.platforms
                and w.get("access_type") in FREE_ACCESS_TYPES
                for w in watch_rows
            )
            if not has_free_on_platform:
                return False
        elif pq.platforms:
            if not any(w.get("platform_group") in pq.platforms for w in watch_rows):
                return False
        elif pq.free_to_watch:
            if not rec.get("free_to_watch") and not any(
                w.get("access_type") in FREE_ACCESS_TYPES for w in watch_rows
            ):
                return False

        return True

    def _filter_ids(self, pq: ParsedQuery, exclude_id: str | None = None) -> list[str]:
        return [
            tid
            for tid, rec in self._records.items()
            if self._matches_filters(rec, pq, exclude_id=exclude_id)
        ]

    def _suggest_relaxations(
        self, pq: ParsedQuery, exclude_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Test dropping one active filter at a time to suggest helpful relaxations."""
        candidates_to_relax: list[tuple[str, str, dict[str, Any]]] = []
        if pq.free_to_watch:
            candidates_to_relax.append(("free_to_watch", "free to watch", {"free_to_watch": False}))
        if pq.platforms:
            candidates_to_relax.append(
                ("platforms", f"platform ({', '.join(pq.platforms)})", {"platforms": []})
            )
        if pq.max_runtime_min is not None:
            candidates_to_relax.append(
                ("max_runtime_min", f"under {pq.max_runtime_min} min", {"max_runtime_min": None})
            )
        if pq.min_runtime_min is not None:
            candidates_to_relax.append(
                ("min_runtime_min", f"over {pq.min_runtime_min} min", {"min_runtime_min": None})
            )
        if pq.max_seasons is not None:
            candidates_to_relax.append(
                ("max_seasons", f"max {pq.max_seasons} season(s)", {"max_seasons": None})
            )
        if pq.era or pq.year_min is not None or pq.year_max is not None:
            candidates_to_relax.append(
                ("era_year", "era / release year", {"era": None, "year_min": None, "year_max": None})
            )
        if pq.intensity:
            candidates_to_relax.append(("intensity", f"intensity ({pq.intensity})", {"intensity": None}))
        if pq.languages:
            candidates_to_relax.append(
                ("languages", f"language ({', '.join(pq.languages)})", {"languages": []})
            )
        if pq.title_type:
            candidates_to_relax.append(("type", f"format ({pq.title_type})", {"title_type": None}))
        if pq.kid_safe:
            candidates_to_relax.append(("kid_safe", "strict kid-safe certificate", {"kid_safe": False}))
        if pq.watch_with:
            candidates_to_relax.append(
                ("watch_with", f"watch with ({', '.join(pq.watch_with)})", {"watch_with": []})
            )

        suggestions: list[dict[str, Any]] = []
        for key, label, overrides in candidates_to_relax:
            relaxed_dict = {**pq.__dict__, **overrides}
            relaxed_pq = ParsedQuery(**relaxed_dict)
            count = len(self._filter_ids(relaxed_pq, exclude_id=exclude_id))
            if count > 0:
                suggestions.append({"filter": key, "label": label, "matching_count": count})

        # Fallback to pairwise relaxations if single-filter drops still yield 0 matches
        if not suggestions and len(candidates_to_relax) >= 2:
            for i in range(len(candidates_to_relax)):
                for j in range(i + 1, len(candidates_to_relax)):
                    k1, l1, o1 = candidates_to_relax[i]
                    k2, l2, o2 = candidates_to_relax[j]
                    relaxed_dict = {**pq.__dict__, **o1, **o2}
                    relaxed_pq = ParsedQuery(**relaxed_dict)
                    count = len(self._filter_ids(relaxed_pq, exclude_id=exclude_id))
                    if count > 0:
                        suggestions.append(
                            {
                                "filter": f"{k1}+{k2}",
                                "label": f"{l1} and {l2}",
                                "matching_count": count,
                            }
                        )

        # Final fallback: suggest relaxing all secondary constraints down to the core format/language
        if not suggestions and candidates_to_relax:
            for key, label, overrides in candidates_to_relax:
                base_pq = ParsedQuery(raw_query=pq.raw_query, vibe_query=pq.vibe_query)
                if key == "languages" and pq.languages:
                    base_pq.languages = pq.languages
                elif key == "platforms" and pq.platforms:
                    base_pq.platforms = pq.platforms
                elif key == "type" and pq.title_type:
                    base_pq.title_type = pq.title_type
                else:
                    continue
                count = len(self._filter_ids(base_pq, exclude_id=exclude_id))
                if count > 0:
                    suggestions.append(
                        {
                            "filter": f"only_{key}",
                            "label": f"everything except {label}",
                            "matching_count": count,
                        }
                    )

        suggestions.sort(key=lambda s: s["matching_count"])
        return suggestions[:4]

    def _query_chroma_candidates(
        self,
        query_embedding: list[float],
        eligible_ids: list[str],
        n_pool: int = 60,
    ) -> list[tuple[str, float]]:
        """Score eligible_ids against query_embedding in ChromaDB."""
        if not eligible_ids:
            return []

        if len(eligible_ids) <= 400:
            res = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_pool, len(eligible_ids)),
                where={"title_id": {"$in": eligible_ids}},
                include=["distances"],
            )
            return list(zip(res["ids"][0], res["distances"][0]))

        # For large candidate sets (> 400), query batches of 400 so recall is 100%
        scored_pairs: list[tuple[str, float]] = []
        for start in range(0, len(eligible_ids), 400):
            batch_ids = eligible_ids[start : start + 400]
            res = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_pool, len(batch_ids)),
                where={"title_id": {"$in": batch_ids}},
                include=["distances"],
            )
            scored_pairs.extend(zip(res["ids"][0], res["distances"][0]))

        scored_pairs.sort(key=lambda x: x[1])
        return scored_pairs[:n_pool]

    def _score_and_rank(
        self,
        candidates: list[tuple[str, float]],
        hidden_gem: bool = False,
        top_k: int = 5,
    ) -> list[RetrievedPick]:
        """Blend vector similarity with rating/vote confidence and popularity."""
        picks: list[RetrievedPick] = []
        for tid, dist in candidates:
            rec = self._records[tid]
            sim = max(0.0, min(1.0, 1.0 - float(dist)))

            rating = float(rec.get("rating") or 5.0)
            votes = int(rec.get("vote_count") or 0)
            confidence = min(1.0, math.log10(votes + 1) / 3.0)
            rating_norm = max(0.0, min(1.0, rating / 10.0))
            quality = rating_norm * (0.4 + 0.6 * confidence)

            pop = float(rec.get("popularity") or 0.0)
            pop_norm = min(1.0, math.log1p(pop) / self._max_log_pop)

            if hidden_gem:
                final = 0.72 * sim + 0.22 * quality + 0.06 * (1.0 - pop_norm)
            else:
                final = 0.78 * sim + 0.16 * quality + 0.06 * pop_norm

            picks.append(
                RetrievedPick(
                    title_id=tid,
                    display=rec,
                    final_score=round(final, 4),
                    similarity_score=round(sim, 4),
                    quality_score=round(quality, 4),
                )
            )

        picks.sort(key=lambda p: p.final_score, reverse=True)
        return picks[:top_k]

    def retrieve(self, user_query: str, top_k: int = 5) -> RetrievalResult:
        """Parse user query, apply hybrid SQLite+ChromaDB retrieval, and return top <= 5 picks."""
        pq = parse_query(user_query)
        if not pq.raw_query or not re.search(r"[a-zA-Z0-9]", pq.raw_query):
            return RetrievalResult(status="empty_query", parsed_query=pq)

        # Bound oversized queries safely before embedding
        bounded_vibe = pq.vibe_query[:800]

        anchor_rec: dict[str, Any] | None = None
        exclude_id: str | None = None
        if pq.more_like_title:
            anchor_rec = self.resolve_anchor_title(pq.more_like_title)
            if anchor_rec is None:
                return RetrievalResult(status="anchor_not_found", parsed_query=pq)
            exclude_id = anchor_rec["title_id"]
            got = self.collection.get(ids=[exclude_id], include=["embeddings"])
            query_embedding = list(got["embeddings"][0])
        else:
            query_embedding = next(self._get_embedder().embed([bounded_vibe])).tolist()

        eligible_ids = self._filter_ids(pq, exclude_id=exclude_id)
        if not eligible_ids:
            relaxations = self._suggest_relaxations(pq, exclude_id=exclude_id)
            return RetrievalResult(
                status="no_matches",
                parsed_query=pq,
                total_candidates=0,
                anchor_title=anchor_rec,
                relaxation_suggestions=relaxations,
            )

        candidates = self._query_chroma_candidates(query_embedding, eligible_ids, n_pool=60)
        picks = self._score_and_rank(candidates, hidden_gem=pq.hidden_gem, top_k=top_k)

        return RetrievalResult(
            status="ok",
            parsed_query=pq,
            picks=picks,
            total_candidates=len(eligible_ids),
            anchor_title=anchor_rec,
        )
