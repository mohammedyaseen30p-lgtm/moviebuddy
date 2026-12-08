"""Phase 2 chunking tests for Movie Buddy."""

import json
import unittest
from pathlib import Path

from src.ingest.chunker import build_chroma_metadata, build_embedding_text

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


class TestPhase2Chunking(unittest.TestCase):
    """Validate 1-document-per-title enriched chunks saved in data/processed/."""

    def test_chunks_count_and_uniqueness(self) -> None:
        chunks = json.loads((PROCESSED / "chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(chunks), 3000)

        ids = [c["id"] for c in chunks]
        self.assertEqual(len(set(ids)), 3000)

        for chunk in chunks:
            self.assertTrue(chunk["text"].strip())
            # Well within BAAI/bge-small-en-v1.5 512-token limit
            self.assertLessEqual(len(chunk["text"].split()), 300)
            self.assertEqual(chunk["metadata"]["title_id"], chunk["id"])
            self.assertTrue(chunk["display"]["where_to_watch"])

    def test_chroma_metadata_contains_only_valid_scalar_types(self) -> None:
        chunks = json.loads((PROCESSED / "chunks.json").read_text(encoding="utf-8"))
        for chunk in chunks:
            for key, val in chunk["metadata"].items():
                self.assertIsInstance(
                    val,
                    (str, int, float, bool),
                    f"Invalid Chroma metadata type for {chunk['id']}.{key}: {type(val)}",
                )

    def test_embedding_text_includes_vibes_and_excludes_content_notes(self) -> None:
        sample = {
            "title_id": "m_999",
            "type": "Movie",
            "title": "Test Film",
            "language": "Kannada",
            "industry": "Sandalwood",
            "release_year": 2022,
            "mood": ["Feel good"],
            "themes": ["Friendship"],
            "intensity": "Light",
            "watch_with": ["Friends"],
            "content_notes": ["Adults only (A)", "Gore"],
            "certification_in": "A",
            "director_or_creator": "Test Director",
            "top_cast": "Actor One, Actor Two",
            "search_text": "Test Film (2022). Kannada Film. A light story.",
        }
        text = build_embedding_text(sample)
        self.assertIn("Mood: Feel good.", text)
        self.assertIn("Themes: Friendship.", text)
        self.assertIn("Intensity: Light.", text)
        self.assertIn("Watch with: Friends.", text)
        self.assertIn("Director: Test Director.", text)
        self.assertNotIn("Gore", text)
        self.assertNotIn("Adults only", text)

        meta = build_chroma_metadata(sample)
        self.assertEqual(meta["certification_in"], "A")
        self.assertNotIn("runtime_min", meta)


if __name__ == "__main__":
    unittest.main()
