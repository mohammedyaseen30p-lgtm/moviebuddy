"""Phase 1: Load and clean all sheets from movie_buddy_starter_3000.xlsx."""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

import openpyxl
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXCEL_PATH = ROOT / "data" / "movie_buddy_starter_3000.xlsx"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"

MULTI_VALUE_COLUMNS = (
    "genres",
    "keywords",
    "mood",
    "themes",
    "watch_with",
    "content_notes",
    "streaming_in",
)
INT_COLUMNS = ("release_year", "runtime_min", "seasons", "episodes", "vote_count")
FLOAT_COLUMNS = ("binge_hours", "rating", "popularity")
BOOL_COLUMNS = ("free_to_watch", "has_plot")


def clean_str(value: Any) -> str | None:
    """Return stripped string or None if empty."""
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()[:10]
    text = str(value).strip()
    return text if text else None


def parse_int(value: Any) -> int | None:
    """Safely cast Excel numeric/string values to int."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return int(round(float(value)))


def parse_float(value: Any) -> float | None:
    """Safely cast Excel numeric/string values to float."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def parse_bool(value: Any) -> bool:
    """Normalize Excel boolean representations (bool, 0/1, 'TRUE'/'FALSE')."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def split_multi_value(value: Any) -> list[str]:
    """Split a comma-separated cell into a deduplicated, order-preserving list."""
    text = clean_str(value)
    if not text:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in text.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


def _read_non_empty_rows(ws: Any) -> list[dict[str, Any]]:
    """Read a worksheet into a list of dicts, skipping blank trailing rows."""
    row_iter = ws.iter_rows(values_only=True)
    raw_header = next(row_iter, None)
    if raw_header is None:
        return []

    headers = [str(h).strip() if h is not None else "" for h in raw_header]
    records: list[dict[str, Any]] = []
    for raw_row in row_iter:
        if not any(cell is not None and str(cell).strip() != "" for cell in raw_row):
            continue
        records.append(dict(zip(headers, raw_row)))
    return records


def clean_titles(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean and normalize the Titles sheet according to the Data dictionary."""
    cleaned: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in raw_rows:
        title_id = clean_str(row.get("title_id"))
        if not title_id or not (title_id.startswith("m_") or title_id.startswith("tv_")):
            raise ValueError(f"Invalid title_id encountered: {row.get('title_id')!r}")
        if title_id in seen_ids:
            raise ValueError(f"Duplicate title_id encountered: {title_id}")
        seen_ids.add(title_id)

        record: dict[str, Any] = {}
        for key, value in row.items():
            if key in INT_COLUMNS:
                record[key] = parse_int(value)
            elif key in FLOAT_COLUMNS:
                record[key] = parse_float(value)
            elif key in BOOL_COLUMNS:
                record[key] = parse_bool(value)
            elif key in MULTI_VALUE_COLUMNS:
                record[key] = split_multi_value(value)
            elif key == "certification_in":
                # Empty certificate must be treated strictly as Unknown, never safe/unsafe.
                cert = clean_str(value)
                record[key] = cert if cert else "Unknown"
            else:
                record[key] = clean_str(value)

        cleaned.append(record)

    return cleaned


def clean_where_to_watch(
    raw_rows: list[dict[str, Any]], valid_title_ids: set[str]
) -> list[dict[str, Any]]:
    """Clean and validate the Where to watch sheet (India availability)."""
    cleaned: list[dict[str, Any]] = []

    for row in raw_rows:
        title_id = clean_str(row.get("title_id"))
        if not title_id or title_id not in valid_title_ids:
            raise ValueError(f"Orphan or missing title_id in Where to watch: {title_id!r}")

        platform = clean_str(row.get("platform"))
        platform_group = clean_str(row.get("platform_group")) or platform
        access_type = clean_str(row.get("access_type"))
        region = clean_str(row.get("region")) or "IN"
        as_of = clean_str(row.get("as_of"))

        if region != "IN":
            continue

        cleaned.append(
            {
                "title_id": title_id,
                "title": clean_str(row.get("title")),
                "platform": platform,
                "platform_group": platform_group,
                "access_type": access_type,
                "region": region,
                "as_of": as_of,
            }
        )

    return cleaned


def clean_reference_sheet(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim string values in Data dictionary and Sources and credits sheets."""
    return [
        {key: clean_str(value) for key, value in row.items()}
        for row in raw_rows
    ]


def run_phase1_ingest(
    excel_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Load all 4 Excel sheets, clean per Data dictionary, and save to data/processed."""
    load_dotenv()
    resolved_excel = excel_path or Path(os.getenv("EXCEL_PATH", str(DEFAULT_EXCEL_PATH)))
    if not resolved_excel.is_absolute():
        resolved_excel = ROOT / resolved_excel

    resolved_out = output_dir or DEFAULT_PROCESSED_DIR
    resolved_out.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.load_workbook(resolved_excel, read_only=True, data_only=True)
    try:
        raw_titles = _read_non_empty_rows(wb["Titles"])
        raw_watch = _read_non_empty_rows(wb["Where to watch"])
        raw_dict = _read_non_empty_rows(wb["Data dictionary"])
        raw_credits = _read_non_empty_rows(wb["Sources and credits"])
    finally:
        wb.close()

    titles = clean_titles(raw_titles)
    valid_ids = {row["title_id"] for row in titles}
    where_to_watch = clean_where_to_watch(raw_watch, valid_ids)
    data_dictionary = clean_reference_sheet(raw_dict)
    sources_and_credits = clean_reference_sheet(raw_credits)

    outputs = {
        "titles.json": titles,
        "where_to_watch.json": where_to_watch,
        "data_dictionary.json": data_dictionary,
        "sources_and_credits.json": sources_and_credits,
    }
    for filename, payload in outputs.items():
        (resolved_out / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = {
        "source_workbook": str(resolved_excel.relative_to(ROOT))
        if resolved_excel.is_relative_to(ROOT)
        else str(resolved_excel),
        "processed_dir": str(resolved_out.relative_to(ROOT))
        if resolved_out.is_relative_to(ROOT)
        else str(resolved_out),
        "row_counts": {
            "Titles": len(titles),
            "Where to watch": len(where_to_watch),
            "Data dictionary": len(data_dictionary),
            "Sources and credits": len(sources_and_credits),
        },
        "validation": {
            "unique_title_ids": len(valid_ids),
            "movies_count": sum(1 for t in titles if t["type"] == "Movie"),
            "series_count": sum(1 for t in titles if t["type"] == "Series"),
            "unknown_certification_count": sum(
                1 for t in titles if t["certification_in"] == "Unknown"
            ),
            "missing_plot_count": sum(1 for t in titles if not t["has_plot"]),
            "titles_with_watch_options": len({w["title_id"] for w in where_to_watch}),
            "free_to_watch_titles": sum(1 for t in titles if t["free_to_watch"]),
        },
    }
    (resolved_out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = run_phase1_ingest()
    print(json.dumps(result, indent=2))
