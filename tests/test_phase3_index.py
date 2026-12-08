"""Phase 3 embeddings, ChromaDB persistence, and SQLite lookup tests."""

import json
import sqlite3
import time
import unittest
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

from src.ingest.build_index import COLLECTION_NAME, DEFAULT_MODEL_NAME

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma"
CATALOG_DB = ROOT / "data" / "catalog.db"


class TestPhase3Index(unittest.TestCase):
    """Validate ChromaDB vector store in data/chroma and SQLite catalog."""

    def test_chroma_collection_has_3000_vectors_and_metadata(self) -> None:
        self.assertTrue(CHROMA_DIR.exists(), "data/chroma directory must exist")
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(name=COLLECTION_NAME)
        self.assertEqual(collection.count(), 3000)

        sample = collection.get(ids=["m_1726"], include=["embeddings", "metadatas", "documents"])
        self.assertEqual(len(sample["ids"]), 1)
        self.assertEqual(len(sample["embeddings"][0]), 384)
        self.assertEqual(sample["metadatas"][0]["title_id"], "m_1726")
        self.assertEqual(sample["metadatas"][0]["language"], "English")
        self.assertIn("Iron Man", sample["documents"][0])

    def test_sqlite_catalog_counts_and_fast_lookup(self) -> None:
        self.assertTrue(CATALOG_DB.exists(), "data/catalog.db must exist")
        conn = sqlite3.connect(CATALOG_DB)
        try:
            t0 = time.perf_counter()
            title_count = conn.execute("SELECT COUNT(*) FROM titles").fetchone()[0]
            watch_count = conn.execute("SELECT COUNT(*) FROM where_to_watch").fetchone()[0]
            row = conn.execute(
                "SELECT display_json FROM titles WHERE title_id = ?", ("m_45002",)
            ).fetchone()
            elapsed = time.perf_counter() - t0
        finally:
            conn.close()

        self.assertEqual(title_count, 3000)
        self.assertEqual(watch_count, 8886)
        self.assertIsNotNone(row)
        display = json.loads(row[0])
        self.assertEqual(display["title"], "Chamatkar")
        self.assertTrue(display["where_to_watch"])
        self.assertLess(elapsed, 0.5)

    def test_semantic_query_with_metadata_filter(self) -> None:
        embedder = TextEmbedding(model_name=DEFAULT_MODEL_NAME)
        q_vec = next(embedder.embed(["light movie about friendship"])).tolist()

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(name=COLLECTION_NAME)
        res = collection.query(
            query_embeddings=[q_vec],
            n_results=5,
            where={"$and": [{"language": "Kannada"}, {"intensity": "Light"}]},
            include=["metadatas", "distances"],
        )
        self.assertGreaterEqual(len(res["ids"][0]), 1)
        for meta in res["metadatas"][0]:
            self.assertEqual(meta["language"], "Kannada")
            self.assertEqual(meta["intensity"], "Light")


if __name__ == "__main__":
    unittest.main()
