"""Phase 5: Groq free-tier generation and deterministic card assembly."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.app.prompts import MOVIE_BUDDY_SYSTEM_PROMPT, build_generation_payload
from src.retrieval.retriever import RetrievalResult, RetrievedPick

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_TEMPERATURE = 0.2
DEFAULT_GROQ_MAX_TOKENS = 500
DEFAULT_GROQ_REASONING_EFFORT = "low"
DEFAULT_GROQ_TIMEOUT = 10.0


@dataclass
class GeneratedPickCard:
    """Strictly grounded UI card assembled deterministically from dataset records."""

    title_id: str
    title: str
    type: str
    release_year: int | None
    language: str | None
    runtime_min: int | None
    seasons: int | None
    episodes: int | None
    rating: float | None
    certification_in: str
    hook: str | None
    overview: str | None
    why_it_matches: str
    where_to_watch: list[dict[str, Any]]
    tmdb_url: str | None
    poster_url: str | None
    final_score: float
    similarity_score: float


@dataclass
class GenerationResult:
    """Complete Phase 5 response ready for Phase 6 guardrails and Phase 7 UI."""

    status: str
    message: str
    cards: list[GeneratedPickCard] = field(default_factory=list)
    relaxation_suggestions: list[dict[str, Any]] = field(default_factory=list)
    model_used: str = DEFAULT_GROQ_MODEL
    used_fallback: bool = False
    fallback_reason: str | None = None


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _fallback_why_it_matches(pick: RetrievedPick, result: RetrievalResult) -> str:
    d = pick.display
    parts: list[str] = []
    if d.get("mood") or d.get("themes"):
        vibes = ", ".join((d.get("mood") or [])[:2] + (d.get("themes") or [])[:2])
        parts.append(f"Matches your vibe with {vibes} tones")
    elif d.get("genres"):
        parts.append(f"A {', '.join(d['genres'][:2])} pick")

    if result.anchor_title:
        parts.append(f"shares thematic and tonal similarity with {result.anchor_title['title']}")
    elif d.get("intensity"):
        parts.append(f"{d['intensity'].lower()} intensity")

    summary = "; ".join(parts) + "." if parts else "Matches your requested filters."
    hook = (d.get("hook") or "").strip()
    if hook:
        return f"{summary} {hook}"
    return summary


def _fallback_message(result: RetrievalResult) -> str:
    if result.status == "empty_query":
        return "Tell me what mood, language, or movie/series vibe you're in the mood for!"
    if result.status == "anchor_not_found":
        target = result.parsed_query.more_like_title or "that title"
        return (
            f"I couldn't find '{target}' in the 3,000-title Movie Buddy dataset, so I can't "
            "base recommendations on it. Try describing the mood, genres, or language you want!"
        )
    if result.status == "no_matches":
        if result.relaxation_suggestions:
            hints = "; ".join(
                f"relax {s['label']} ({s['matching_count']} matches)"
                for s in result.relaxation_suggestions[:3]
            )
            return (
                "Nothing in the 3,000-title dataset matched all of your filters together. "
                f"Try one of these relaxations: {hints}."
            )
        return (
            "Nothing in the 3,000-title dataset matched all of your filters. "
            "Try loosening your platform, runtime, or era constraints."
        )
    if result.anchor_title:
        return (
            f"Here are {len(result.picks)} dataset picks similar to "
            f"{result.anchor_title['title']}:"
        )
    return f"Here are {len(result.picks)} picks from the Movie Buddy dataset:"


def _deduplicate_watch_rows(watch_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str | None, str | None, str | None]] = set()
    unique_rows: list[dict[str, Any]] = []
    for row in watch_rows:
        key = (row.get("platform_group"), row.get("access_type"), row.get("as_of"))
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(
            {
                "platform": row.get("platform"),
                "platform_group": row.get("platform_group"),
                "access_type": row.get("access_type"),
                "region": row.get("region", "IN"),
                "as_of": row.get("as_of"),
            }
        )
    return unique_rows


def _assemble_card(pick: RetrievedPick, why_it_matches: str) -> GeneratedPickCard:
    d = pick.display
    return GeneratedPickCard(
        title_id=pick.title_id,
        title=d["title"],
        type=d["type"],
        release_year=d.get("release_year"),
        language=d.get("language"),
        runtime_min=d.get("runtime_min"),
        seasons=d.get("seasons"),
        episodes=d.get("episodes"),
        rating=d.get("rating"),
        certification_in=d.get("certification_in") or "Unknown",
        hook=d.get("hook"),
        overview=d.get("overview"),
        why_it_matches=why_it_matches,
        where_to_watch=_deduplicate_watch_rows(d.get("where_to_watch", [])),
        tmdb_url=d.get("tmdb_url"),
        poster_url=d.get("poster_url"),
        final_score=pick.final_score,
        similarity_score=pick.similarity_score,
    )


class MovieBuddyGenerator:
    """Groq free-tier generator with strict retrieved-only grounding and fallback."""

    def __init__(self, client: Any | None = None) -> None:
        load_dotenv(override=True)
        self.api_key = (os.getenv("GROQ_API_KEY") or "").strip()
        self.model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        self.temperature = float(os.getenv("GROQ_TEMPERATURE", str(DEFAULT_GROQ_TEMPERATURE)))
        self.max_tokens = int(os.getenv("GROQ_MAX_TOKENS", str(DEFAULT_GROQ_MAX_TOKENS)))
        self.reasoning_effort = os.getenv(
            "GROQ_REASONING_EFFORT", DEFAULT_GROQ_REASONING_EFFORT
        ).strip()
        self.timeout = float(os.getenv("GROQ_TIMEOUT_SECONDS", str(DEFAULT_GROQ_TIMEOUT)))
        self._client = client

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        self._client = Groq(api_key=self.api_key, timeout=self.timeout)
        return self._client

    def _call_groq_json(self, user_payload: str) -> dict[str, Any]:
        client = self._get_client()
        if client is None:
            raise RuntimeError("missing_groq_api_key")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": MOVIE_BUDDY_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort and "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = self.reasoning_effort

        completion = client.chat.completions.create(**kwargs)
        raw_content = completion.choices[0].message.content or ""
        parsed = json.loads(_strip_json_fences(raw_content))
        if not isinstance(parsed, dict):
            raise ValueError("groq_response_not_json_object")
        return parsed

    def generate(self, retrieval_result: RetrievalResult) -> GenerationResult:
        """Generate grounded response and deterministic cards from RetrievalResult."""
        if retrieval_result.status == "empty_query":
            return GenerationResult(
                status="empty_query",
                message=_fallback_message(retrieval_result),
                model_used=self.model,
            )

        user_payload = build_generation_payload(retrieval_result)
        used_fallback = False
        fallback_reason: str | None = None
        llm_output: dict[str, Any] | None = None

        try:
            llm_output = self._call_groq_json(user_payload)
        except Exception as exc:  # noqa: BLE001 — graceful fallback for 429/timeout/missing key
            used_fallback = True
            fallback_reason = str(exc)

        if retrieval_result.status in {"no_matches", "anchor_not_found"}:
            msg = (
                (llm_output or {}).get("message")
                if llm_output and isinstance(llm_output.get("message"), str)
                else _fallback_message(retrieval_result)
            )
            return GenerationResult(
                status=retrieval_result.status,
                message=msg.strip() or _fallback_message(retrieval_result),
                cards=[],
                relaxation_suggestions=retrieval_result.relaxation_suggestions,
                model_used=self.model,
                used_fallback=used_fallback,
                fallback_reason=fallback_reason,
            )

        # Ground LLM explanations strictly to retrieved title_ids (reject any invented IDs)
        retrieved_ids = {p.title_id for p in retrieval_result.picks}
        reasons_by_id: dict[str, str] = {}
        if llm_output and isinstance(llm_output.get("picks"), list):
            for item in llm_output["picks"]:
                if not isinstance(item, dict):
                    continue
                tid = item.get("title_id")
                why = item.get("why_it_matches")
                if tid in retrieved_ids and isinstance(why, str) and why.strip():
                    reasons_by_id[tid] = why.strip()

        cards: list[GeneratedPickCard] = []
        for pick in retrieval_result.picks:
            why = reasons_by_id.get(pick.title_id) or _fallback_why_it_matches(
                pick, retrieval_result
            )
            cards.append(_assemble_card(pick, why))

        message = (
            llm_output.get("message").strip()
            if llm_output
            and isinstance(llm_output.get("message"), str)
            and llm_output.get("message").strip()
            else _fallback_message(retrieval_result)
        )

        return GenerationResult(
            status="ok",
            message=message,
            cards=cards,
            model_used=self.model,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )
