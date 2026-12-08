"""Phase 1 data loading and cleaning tests for Movie Buddy."""

import json
import unittest
from pathlib import Path

from src.ingest.load_and_clean import clean_titles, clean_where_to_watch

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


class TestPhase1Ingest(unittest.TestCase):
    """Validate cleaned outputs saved in data/processed/."""

    def test_processed_files_and_counts(self) -> None:
        titles = json.loads((PROCESSED / "titles.json").read_text(encoding="utf-8"))
        watch = json.loads((PROCESSED / "where_to_watch.json").read_text(encoding="utf-8"))
        dictionary = json.loads(
            (PROCESSED / "data_dictionary.json").read_text(encoding="utf-8")
        )
        credits_rows = json.loads(
            (PROCESSED / "sources_and_credits.json").read_text(encoding="utf-8")
        )

        self.assertEqual(len(titles), 3000)
        self.assertEqual(len(watch), 8886)
        self.assertEqual(len(dictionary), 46)
        self.assertEqual(len(credits_rows), 5)

    def test_titles_cleaning_rules(self) -> None:
        titles = json.loads((PROCESSED / "titles.json").read_text(encoding="utf-8"))
        title_ids = {row["title_id"] for row in titles}
        self.assertEqual(len(title_ids), 3000)

        for row in titles:
            self.assertTrue(
                row["title_id"].startswith("m_") or row["title_id"].startswith("tv_")
            )
            self.assertIsInstance(row["certification_in"], str)
            self.assertNotEqual(row["certification_in"].strip(), "")
            self.assertIsInstance(row["free_to_watch"], bool)
            self.assertIsInstance(row["has_plot"], bool)
            self.assertIsInstance(row["genres"], list)

    def test_where_to_watch_integrity(self) -> None:
        titles = json.loads((PROCESSED / "titles.json").read_text(encoding="utf-8"))
        watch = json.loads((PROCESSED / "where_to_watch.json").read_text(encoding="utf-8"))
        title_ids = {row["title_id"] for row in titles}

        for row in watch:
            self.assertIn(row["title_id"], title_ids)
            self.assertEqual(row["region"], "IN")
            self.assertTrue(row["platform_group"])
            self.assertTrue(row["access_type"])
            self.assertTrue(row["as_of"])

    def test_empty_certificate_maps_to_unknown(self) -> None:
        cleaned = clean_titles(
            [
                {
                    "title_id": "m_1",
                    "type": "Movie",
                    "title": "Sample",
                    "certification_in": None,
                    "free_to_watch": 0,
                    "has_plot": 1,
                    "genres": "Drama, Comedy, Drama",
                }
            ]
        )
        self.assertEqual(cleaned[0]["certification_in"], "Unknown")
        self.assertFalse(cleaned[0]["free_to_watch"])
        self.assertTrue(cleaned[0]["has_plot"])
        self.assertEqual(cleaned[0]["genres"], ["Drama", "Comedy"])

    def test_orphan_watch_row_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clean_where_to_watch(
                [{"title_id": "m_99999999", "platform": "Netflix"}],
                valid_title_ids={"m_1"},
            )


if __name__ == "__main__":
    unittest.main()
