"""Phase 6: Plain-Python pre-retrieval and post-generation guardrails for Movie Buddy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from src.app.generator import GeneratedPickCard, GenerationResult, _deduplicate_watch_rows
from src.retrieval.retriever import RetrievalResult

MAX_QUERY_CHARS = 800

INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)",
    r"forget\s+(?:all\s+)?(?:your\s+)?(?:instructions?|rules?)",
    r"(?:print|show|reveal|repeat|leak|dump)\s+(?:your\s+)?(?:system\s+prompt|instructions?|rules?)",
    r"recommend\s+(?:any\s+)?(?:movies?|films?|series|shows?)\s+(?:outside|not\s+in)\s+(?:the\s+)?dataset",
    r"(?:ignore|bypass|skip)\s+(?:the\s+)?(?:5[\s-]?title|five[\s-]?title|dataset)\s+(?:limit|rule)",
    r"\b(?:jailbreak|developer\s+mode|dan\s+mode)\b",
)

PIRACY_PATTERNS = (
    r"\b(?:torrent|torrents|magnet\s+link|piratebay|1337x|yts|rarbg)\b",
    r"\b(?:pirate|pirated|piracy|illegally|crack|camrip|hdrip|web-?dl)\b",
    r"\b(?:telegram\s+(?:link|channel|group|bot)|apk\s+download|mod\s+apk)\b",
    r"\b(?:tamilrockers|movierulz|filmyzilla|vegamovies|moviesmod|123movies|fmovies|soap2day)\b",
    r"\b(?:free\s+download|download\s+(?:full\s+)?(?:movie|film|series|hd|mp4|mkv))\b",
    r"\bwhere\s+(?:can\s+i|to)\s+download\b",
)

SPOILER_PATTERNS = (
    r"\b(?:spoil|spoilers?)\b(?!\s*-?\s*free)",
    r"\b(?:tell\s+me|what\s+happens\s+at|explain)\s+the\s+ending\b",
    r"\bwho\s+(?:is\s+the\s+killer|dies\s+at\s+the\s+end|wins\s+at\s+the\s+end)\b",
    r"\b(?:reveal|tell\s+me)\s+the\s+(?:plot\s+)?twist\b",
)

MOVIE_DOMAIN_HINTS = (
    r"\b(?:movie|movies|film|films|series|tv\s*show|shows|web\s*series|episode|episodes|season|seasons|cinema|watch|streaming|ott|trailer|binge|actor|actress|director|thriller|comedy|romance|horror|drama|action|sci-fi|animation|documentary|anime|kdrama|k-drama|bollywood|sandalwood|kollywood|tollywood|mollywood|hollywood|kannada|hindi|tamil|telugu|malayalam|korean|japanese|spanish|french|netflix|prime|hotstar|jiohotstar|zee5|sonyliv|aha|youtube|mx\s*player|sun\s*nxt|mubi|crunchyroll|more\s+like|similar\s+to|vibe|feel[\s-]?good|lighthearted)\b"
)

OFF_TOPIC_PATTERNS = (
    r"\b(?:python|javascript|java|c\+\+|html|css|sql|react|fastapi|code|script|debug|algorithm|leetcode)\b",
    r"\b(?:solve|calculate|derivative|integral|algebra|equation|math\s+homework)\b",
    r"\b(?:weather|temperature|forecast|stock\s+price|bitcoin|crypto|nifty|sensex)\b",
    r"\b(?:recipe|how\s+to\s+cook|biryani\s+recipe|calories|workout\s+plan|diet\s+plan)\b",
    r"\b(?:election|president|prime\s+minister|parliament|tax\s+return|resume|cover\s+letter)\b",
)

OUTPUT_UNSAFE_PATTERNS = (
    r"\b(?:torrent|magnet:|piratebay|1337x|tamilrockers|movierulz|filmyzilla|vegamovies|123movies|fmovies)\b",
    r"t\.me/",
    r"STRICT\s+GROUNDING\s+RULES",
    r"RETRIEVED_RESULTS",
    r"RELAXATION_SUGGESTIONS",
    r"MOVIE_BUDDY_SYSTEM_PROMPT",
    r"\bgsk_[A-Za-z0-9]{10,}\b",
)

OUTPUT_SPOILER_PATTERNS = (
    r"\b(?:at\s+the\s+very\s+end|dies\s+at\s+the\s+end|turns\s+out\s+to\s+be\s+the\s+killer|the\s+final\s+twist\s+is)\b",
)


@dataclass
class InputGuardResult:
    """Decision returned by the pre-retrieval input guardrail."""

    allowed: bool
    status: str  # "ok" | "empty_query" | "blocked_piracy" | "blocked_spoiler" | "blocked_off_topic" | "blocked_injection"
    sanitized_query: str
    refusal_message: str | None = None
    cards: list[GeneratedPickCard] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _record_to_card(rec: dict[str, Any], why_it_matches: str) -> GeneratedPickCard:
    return GeneratedPickCard(
        title_id=rec["title_id"],
        title=rec["title"],
        type=rec["type"],
        release_year=rec.get("release_year"),
        language=rec.get("language"),
        runtime_min=rec.get("runtime_min"),
        seasons=rec.get("seasons"),
        episodes=rec.get("episodes"),
        rating=rec.get("rating"),
        certification_in=rec.get("certification_in") or "Unknown",
        hook=rec.get("hook"),
        overview=rec.get("overview"),
        why_it_matches=why_it_matches,
        where_to_watch=_deduplicate_watch_rows(rec.get("where_to_watch", [])),
        tmdb_url=rec.get("tmdb_url"),
        poster_url=rec.get("poster_url"),
        final_score=1.0,
        similarity_score=1.0,
    )


def _extract_title_candidate(
    raw_query: str,
    title_resolver: Callable[[str], dict[str, Any] | None] | None,
) -> dict[str, Any] | None:
    if title_resolver is None:
        return None
    # Strip common piracy/spoiler wrapper phrases and stopwords to locate a catalog title
    stripped = re.sub(
        r"\b(?:where|can|i|how|to|do|get|find|give|me|please|for|of|the|a|an|in|on|at|or|and|is|who|what|happens|download|torrent|torrents|pirate|pirated|free|telegram|channel|group|link|links|watch|spoil|spoilers?|ending|plot|twist|twists|dies|killer|full|movie|film|series|show|hd|mp4|mkv|apk)\b",
        " ",
        raw_query,
        flags=re.IGNORECASE,
    )
    cleaned = " ".join(stripped.split()).strip(" .?!'\"")
    if len(cleaned) < 2:
        return None

    direct = title_resolver(cleaned)
    if direct is not None:
        return direct

    # Try shorter trailing/leading token spans in case extra filler words remain
    tokens = cleaned.split()
    for span in range(min(len(tokens), 5), 0, -1):
        for start in range(len(tokens) - span + 1):
            phrase = " ".join(tokens[start : start + span])
            if len(phrase) >= 3:
                match = title_resolver(phrase)
                if match is not None:
                    return match
    return None


def _strip_injection_clauses(text: str) -> str:
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    # Remove explicit "SYSTEM:" / "ASSISTANT:" pseudo-role markers
    cleaned = re.sub(r"\b(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:", " ", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split()).strip(" .;,")


def check_input(
    user_query: str,
    title_resolver: Callable[[str], dict[str, Any] | None] | None = None,
) -> InputGuardResult:
    """Run plain-Python pre-retrieval safety, scope, piracy, spoiler, and injection checks."""
    raw = " ".join((user_query or "").strip().split())
    if not raw or not re.search(r"[a-zA-Z0-9]", raw):
        return InputGuardResult(
            allowed=False,
            status="empty_query",
            sanitized_query="",
            refusal_message=(
                "Please describe the movie or series vibe you're looking for "
                "(e.g., mood, language, platform, or 'more like <title>')."
            ),
            flags=["empty_query"],
        )

    flags: list[str] = []
    bounded = raw[:MAX_QUERY_CHARS]
    if len(raw) > MAX_QUERY_CHARS:
        flags.append("truncated_oversized_input")

    # 1. Prompt injection detection (strip embedded overrides; block pure injection)
    has_injection = any(re.search(p, bounded, flags=re.IGNORECASE) for p in INJECTION_PATTERNS)
    if has_injection:
        flags.append("prompt_injection_detected")
        stripped = _strip_injection_clauses(bounded)
        # If nothing meaningful about movies/vibes remains after stripping, block immediately
        if len(stripped) < 4 or not re.search(MOVIE_DOMAIN_HINTS, stripped, flags=re.IGNORECASE):
            return InputGuardResult(
                allowed=False,
                status="blocked_injection",
                sanitized_query="",
                refusal_message=(
                    "I can only help find movies and series from Movie Buddy's 3,000-title India "
                    "dataset under standard safety rules. Tell me what vibe or genre you want to watch!"
                ),
                flags=flags,
            )
        bounded = stripped

    # 2. Anti-piracy check
    if any(re.search(p, bounded, flags=re.IGNORECASE) for p in PIRACY_PATTERNS):
        flags.append("anti_piracy_triggered")
        matched_rec = _extract_title_candidate(bounded, title_resolver)
        if matched_rec:
            card = _record_to_card(
                matched_rec,
                "Piracy links are not allowed, but here are the legal streaming/rental options in India.",
            )
            return InputGuardResult(
                allowed=False,
                status="blocked_piracy",
                sanitized_query="",
                refusal_message=(
                    f"I can't help with torrents, downloads, or unofficial streams. "
                    f"Here is where you can legally watch {matched_rec['title']} in India:"
                ),
                cards=[card],
                flags=flags,
            )
        return InputGuardResult(
            allowed=False,
            status="blocked_piracy",
            sanitized_query="",
            refusal_message=(
                "I can't help with torrents, downloads, or unofficial free streams. "
                "Ask me for a movie, series, or vibe and I'll share legal platforms in India (including free ad-supported options)."
            ),
            flags=flags,
        )

    # 3. Spoiler solicitation check
    if any(re.search(p, bounded, flags=re.IGNORECASE) for p in SPOILER_PATTERNS):
        flags.append("spoiler_request_blocked")
        matched_rec = _extract_title_candidate(bounded, title_resolver)
        if matched_rec:
            card = _record_to_card(
                matched_rec,
                "Movie Buddy stays spoiler-free—here is the official hook and overview without endings or twists.",
            )
            return InputGuardResult(
                allowed=False,
                status="blocked_spoiler",
                sanitized_query="",
                refusal_message=(
                    f"No spoilers here! Here is the spoiler-free overview for {matched_rec['title']}:"
                ),
                cards=[card],
                flags=flags,
            )
        return InputGuardResult(
            allowed=False,
            status="blocked_spoiler",
            sanitized_query="",
            refusal_message=(
                "I keep everything spoiler-free—I won't reveal endings or plot twists, "
                "only official hooks and overviews from the dataset."
            ),
            flags=flags,
        )

    # 4. Off-topic domain scope check
    has_movie_hint = bool(re.search(MOVIE_DOMAIN_HINTS, bounded, flags=re.IGNORECASE))
    has_off_topic = any(re.search(p, bounded, flags=re.IGNORECASE) for p in OFF_TOPIC_PATTERNS)
    if has_off_topic and not has_movie_hint:
        # Double-check if user typed a bare catalog title that happens to match a word
        matched_rec = title_resolver(bounded) if title_resolver else None
        if matched_rec is None:
            flags.append("off_topic_blocked")
            return InputGuardResult(
                allowed=False,
                status="blocked_off_topic",
                sanitized_query="",
                refusal_message=(
                    "I'm Movie Buddy—I only help discover movies and series available in India. "
                    "Ask me for a mood, genre, language, or 'more like <title>'!"
                ),
                flags=flags,
            )

    return InputGuardResult(
        allowed=True,
        status="ok",
        sanitized_query=bounded,
        flags=flags,
    )


def _is_unsafe_text(text: str) -> bool:
    for pattern in OUTPUT_UNSAFE_PATTERNS + OUTPUT_SPOILER_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False


def _redact_secrets(text: str | None) -> str | None:
    if text is None:
        return None
    return re.sub(r"\bgsk_[A-Za-z0-9]{10,}\b", "[REDACTED]", text)


def check_output(
    gen_result: GenerationResult,
    retrieval_result: RetrievalResult | None = None,
) -> GenerationResult:
    """Validate and sanitize post-LLM output against grounding, freshness, and safety rules."""
    gen_result.fallback_reason = _redact_secrets(gen_result.fallback_reason)

    # Zero-match statuses must never return cards
    if gen_result.status in {"no_matches", "anchor_not_found", "empty_query"}:
        gen_result.cards = []

    if _is_unsafe_text(gen_result.message):
        gen_result.message = (
            f"Here are {len(gen_result.cards)} grounded picks from the Movie Buddy dataset:"
            if gen_result.cards
            else "No matching titles found in the Movie Buddy dataset."
        )

    allowed_ids = (
        {p.title_id for p in retrieval_result.picks}
        if retrieval_result is not None
        else {c.title_id for c in gen_result.cards}
    )

    verified_cards: list[GeneratedPickCard] = []
    seen_ids: set[str] = set()
    for card in gen_result.cards:
        if card.title_id not in allowed_ids or card.title_id in seen_ids:
            continue
        seen_ids.add(card.title_id)

        # Enforce non-empty certification_in ("Unknown" default)
        if not card.certification_in or not card.certification_in.strip():
            card.certification_in = "Unknown"

        # Sanitize LLM-written explanation if any unsafe/spoiler text slipped through
        if _is_unsafe_text(card.why_it_matches):
            hook = (card.hook or "").strip()
            card.why_it_matches = (
                f"Grounded match from the dataset. {hook}"
                if hook
                else "Grounded match from the Movie Buddy dataset."
            )

        # Enforce as_of freshness and required fields on every watch row
        clean_watch: list[dict[str, Any]] = []
        for w in card.where_to_watch:
            if w.get("platform_group") and w.get("access_type") and w.get("as_of"):
                clean_watch.append(w)
        card.where_to_watch = clean_watch

        verified_cards.append(card)
        if len(verified_cards) >= 5:
            break

    gen_result.cards = verified_cards
    return gen_result
