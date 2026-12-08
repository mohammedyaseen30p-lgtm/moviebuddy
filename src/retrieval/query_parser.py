"""Phase 4: Deterministic natural-language query and filter parser for Movie Buddy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LANGUAGE_ALIASES: dict[str, str] = {
    "kannada": "Kannada",
    "sandalwood": "Kannada",
    "hindi": "Hindi",
    "bollywood": "Hindi",
    "tamil": "Tamil",
    "kollywood": "Tamil",
    "telugu": "Telugu",
    "tollywood": "Telugu",
    "malayalam": "Malayalam",
    "mollywood": "Malayalam",
    "english": "English",
    "hollywood": "English",
    "korean": "Korean",
    "kdrama": "Korean",
    "k-drama": "Korean",
    "japanese": "Japanese",
    "anime": "Japanese",
    "spanish": "Spanish",
    "french": "French",
}

PLATFORM_ALIASES: list[tuple[str, str]] = [
    ("amazon prime video", "Amazon Prime Video"),
    ("prime video add on", "Prime Video add on"),
    ("prime video", "Amazon Prime Video"),
    ("amazon prime", "Amazon Prime Video"),
    ("jiohotstar", "JioHotstar"),
    ("jio hotstar", "JioHotstar"),
    ("disney+ hotstar", "JioHotstar"),
    ("disney hotstar", "JioHotstar"),
    ("hotstar", "JioHotstar"),
    ("netflix", "Netflix"),
    ("zee5", "ZEE5"),
    ("zee 5", "ZEE5"),
    ("sonyliv", "SonyLIV"),
    ("sony liv", "SonyLIV"),
    ("sun nxt", "Sun NXT"),
    ("sunnxt", "Sun NXT"),
    ("mx player", "MX Player"),
    ("youtube", "YouTube"),
    ("apple tv+", "Apple TV"),
    ("apple tv", "Apple TV"),
    ("vi movies", "Vi Movies and TV"),
    ("lionsgate", "Lionsgate Play"),
    ("manoramamax", "ManoramaMAX"),
    ("crunchyroll", "Crunchyroll"),
    ("mubi", "MUBI"),
    ("shemaroo", "ShemarooMe"),
    ("hungama", "Hungama Play"),
    ("google play", "Google Play Movies"),
    ("aha", "aha"),
]

CONTENT_AVOIDANCE_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:gore|gory|blood)\b", "Gore"),
    (r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:violence|violent|brutal)\b", "Violence"),
    (r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:drugs|drug)\b", "Drugs"),
    (
        r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:sexual\s+content|nudity|sex|nsfw)\b",
        "Sexual content",
    ),
    (
        r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:suicide|self[\s-]harm)\b",
        "Suicide or self harm",
    ),
    (
        r"\b(?:no|without|avoid|skip|not)\s+(?:any\s+)?(?:adults?\s+only|adult\s+content|a-rated)\b",
        "Adults only (A)",
    ),
]


@dataclass
class ParsedQuery:
    """Structured filters + semantic vibe extracted from a user request."""

    raw_query: str
    vibe_query: str
    languages: list[str] = field(default_factory=list)
    title_type: str | None = None
    era: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    max_runtime_min: int | None = None
    min_runtime_min: int | None = None
    max_seasons: int | None = None
    max_binge_hours: float | None = None
    platforms: list[str] = field(default_factory=list)
    free_to_watch: bool = False
    intensity: str | None = None
    watch_with: list[str] = field(default_factory=list)
    kid_safe: bool = False
    certifications: list[str] = field(default_factory=list)
    avoid_content_notes: list[str] = field(default_factory=list)
    hidden_gem: bool = False
    more_like_title: str | None = None

    def active_filters_summary(self) -> dict[str, object]:
        """Return a dict of active non-empty filters for display & relaxation."""
        summary: dict[str, object] = {}
        if self.title_type:
            summary["type"] = self.title_type
        if self.languages:
            summary["languages"] = self.languages
        if self.era:
            summary["era"] = self.era
        if self.year_min is not None:
            summary["year_min"] = self.year_min
        if self.year_max is not None:
            summary["year_max"] = self.year_max
        if self.max_runtime_min is not None:
            summary["max_runtime_min"] = self.max_runtime_min
        if self.min_runtime_min is not None:
            summary["min_runtime_min"] = self.min_runtime_min
        if self.max_seasons is not None:
            summary["max_seasons"] = self.max_seasons
        if self.max_binge_hours is not None:
            summary["max_binge_hours"] = self.max_binge_hours
        if self.platforms:
            summary["platforms"] = self.platforms
        if self.free_to_watch:
            summary["free_to_watch"] = True
        if self.intensity:
            summary["intensity"] = self.intensity
        if self.watch_with:
            summary["watch_with"] = self.watch_with
        if self.kid_safe:
            summary["kid_safe"] = True
        if self.certifications:
            summary["certifications"] = self.certifications
        if self.avoid_content_notes:
            summary["avoid_content_notes"] = self.avoid_content_notes
        if self.hidden_gem:
            summary["hidden_gem"] = True
        if self.more_like_title:
            summary["more_like_title"] = self.more_like_title
        return summary


def _extract_more_like_title(text: str) -> str | None:
    """Extract target title from 'more like <title>' or 'similar to <title>'."""
    patterns = [
        r"(?:more\s+like|similar\s+to|movies\s+like|films\s+like|series\s+like|shows\s+like)\s+['\"]?(.+?)['\"]?$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).strip()
        # Trim trailing filter clauses such as ", but in Tamil" or "on Netflix"
        candidate = re.split(
            r"\s*(?:,|but\b|\bon\s+(?:netflix|prime|amazon|hotstar|jiohotstar|zee5|sonyliv|youtube|aha)\b|\bin\s+(?:kannada|hindi|tamil|telugu|malayalam|english|korean|japanese|spanish|french)\b|\bunder\s+\d+|\bfree\s+to\s+watch\b)",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .?!'\"")
        if candidate:
            return candidate
    return None


def parse_query(raw_query: str) -> ParsedQuery:
    """Parse natural-language movie/series request into structured filters + vibe."""
    cleaned = " ".join((raw_query or "").strip().split())
    lower = cleaned.lower()
    pq = ParsedQuery(raw_query=cleaned, vibe_query=cleaned)

    # 1. "More like <title>" anchor detection
    pq.more_like_title = _extract_more_like_title(cleaned)

    # 2. Type (Movie vs Series)
    has_movie_word = bool(re.search(r"\b(?:movies?|films?)\b", lower))
    has_series_word = bool(
        re.search(r"\b(?:series|tv\s*shows?|web\s*series|shows?|k-?dramas?|seasons?)\b", lower)
    )
    if has_movie_word and not has_series_word:
        pq.title_type = "Movie"
    elif has_series_word and not has_movie_word:
        pq.title_type = "Series"

    # 3. Languages & industries (OR filter)
    seen_langs: set[str] = set()
    for alias, canonical in LANGUAGE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lower) and canonical not in seen_langs:
            seen_langs.add(canonical)
            pq.languages.append(canonical)

    # Special hint: "prime" alone shouldn't trigger unless clear; check platform aliases cleanly
    seen_platforms: set[str] = set()
    for alias, canonical in PLATFORM_ALIASES:
        # Avoid matching "aha" inside words or "prime" in "prime minister"
        if alias == "aha":
            matched = bool(re.search(r"\bon\s+aha\b|\baha\b", lower))
        else:
            matched = bool(re.search(rf"\b{re.escape(alias)}\b", lower))
        if matched and canonical not in seen_platforms:
            seen_platforms.add(canonical)
            pq.platforms.append(canonical)
    if not pq.platforms and re.search(r"\bon\s+prime\b", lower):
        pq.platforms.append("Amazon Prime Video")

    # 4. Free to watch (avoid matching 'spoiler free' or 'ad free')
    if re.search(r"\b(?:free\s+to\s+watch|watch\s+(?:it\s+)?for\s+free|free\s+movies?|free\s+series|free\s+on\b|for\s+free)\b", lower):
        pq.free_to_watch = True

    # 5. Era & Year bounds
    era_match = re.search(r"\b(19[3-9]0|20[0-2]0)s\b", lower)
    if era_match:
        pq.era = f"{era_match.group(1)}s"
    else:
        short_decade = re.search(r"\b([789]0)s\b", lower)
        if short_decade:
            pq.era = f"19{short_decade.group(1)}s"

    between_match = re.search(r"\bbetween\s+(19\d{2}|20\d{2})\s+and\s+(19\d{2}|20\d{2})\b", lower)
    if between_match:
        y1, y2 = int(between_match.group(1)), int(between_match.group(2))
        pq.year_min, pq.year_max = min(y1, y2), max(y1, y2)
    else:
        after_match = re.search(r"\b(?:after|since|from)\s+(19\d{2}|20\d{2})\b", lower)
        if after_match:
            pq.year_min = int(after_match.group(1))
        before_match = re.search(r"\b(?:before|until|pre-?)\s*(19\d{2}|20\d{2})\b", lower)
        if before_match:
            pq.year_max = int(before_match.group(1))
        if pq.year_min is None and pq.year_max is None and pq.era is None:
            exact_year = re.search(r"\b(19[3-9]\d|20[0-2]\d)\b", lower)
            if exact_year:
                yr = int(exact_year.group(1))
                pq.year_min = yr
                pq.year_max = yr

    # 6. Runtime / Length / Seasons / Binge hours
    hr_match = re.search(r"\b(?:under|less\s+than|below|max|within)\s+(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\b", lower)
    min_match = re.search(r"\b(?:under|less\s+than|below|max|within)\s+(\d+)\s*(?:mins?|minutes?)\b", lower)
    if hr_match:
        pq.max_runtime_min = int(round(float(hr_match.group(1)) * 60))
    elif min_match:
        pq.max_runtime_min = int(min_match.group(1))
    elif re.search(r"\bshort\s+(?:movie|film)s?\b", lower):
        pq.max_runtime_min = 100

    over_hr = re.search(r"\b(?:over|more\s+than|above|at\s+least)\s+(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\b", lower)
    if over_hr:
        pq.min_runtime_min = int(round(float(over_hr.group(1)) * 60))

    seasons_match = re.search(r"\b(?:under|max|only|just|up\s+to)?\s*(\d+)\s*seasons?\b", lower)
    if seasons_match:
        pq.max_seasons = int(seasons_match.group(1))
    elif re.search(r"\bmini[\s-]?series\b|\blimited\s+series\b|\bone\s+season\b", lower):
        pq.max_seasons = 1

    # 7. Intensity
    if re.search(r"\b(?:light|lighthearted|light-hearted|easygoing|breezy|feel[\s-]?good|comforting)\b", lower):
        pq.intensity = "Light"
    elif re.search(r"\b(?:heavy|intense|dark|gritty|bleak|brutal|disturbing)\b", lower) and not re.search(
        r"\b(?:nothing|not|no)\s+(?:too\s+)?(?:heavy|dark|intense)\b", lower
    ):
        pq.intensity = "Heavy"

    # 8. Watch with
    if re.search(r"\b(?:family|parents|mom|dad|kids|children)\b", lower):
        pq.watch_with.append("Family")
    if re.search(r"\b(?:friends|buddies|gang|roommates)\b", lower):
        pq.watch_with.append("Friends")
    if re.search(r"\b(?:date\s+night|date|partner|girlfriend|boyfriend|spouse)\b", lower):
        pq.watch_with.append("Date")
    if re.search(r"\b(?:alone|solo|by\s+myself)\b", lower):
        pq.watch_with.append("Alone")

    # 9. Kid-safe & explicit certificates
    if re.search(r"\b(?:kid[\s-]?safe|for\s+kids|for\s+children|child[\s-]?friendly|u[\s-]?rated|family[\s-]?safe)\b", lower):
        pq.kid_safe = True
    if re.search(r"\bu[\s-]?rated\b|\bonly\s+u\b", lower):
        pq.certifications = ["U"]

    # 10. Negative content avoidance
    for pattern, note in CONTENT_AVOIDANCE_PATTERNS:
        if re.search(pattern, lower) and note not in pq.avoid_content_notes:
            pq.avoid_content_notes.append(note)
    if re.search(r"\b(?:nothing|not|no)\s+(?:too\s+)?(?:heavy|intense)\b", lower):
        pq.intensity = "Light"

    # 11. Hidden gem preference
    if re.search(r"\b(?:hidden\s+gems?|underrated|lesser[\s-]?known|under[\s-]?the[\s-]?radar)\b", lower):
        pq.hidden_gem = True

    return pq
