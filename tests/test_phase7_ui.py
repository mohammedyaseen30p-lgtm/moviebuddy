"""Phase 7 FastAPI server and UI end-to-end tests."""

import unittest

from fastapi.testclient import TestClient

from src.app.server import app


class TestPhase7UIAndServer(unittest.TestCase):
    """Verify FastAPI routes, HTML UI contract, and Phase 6 guardrail integration."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_index_serves_ui_with_required_elements(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("Movie Buddy", html)
        self.assertIn('id="chat-form"', html)
        self.assertEqual(html.count('class="example-chip"'), 4)
        self.assertIn(
            "This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch.",
            html,
        )
        self.assertIn('/static/app.js', html)

    def test_static_js_served(self) -> None:
        resp = self.client.get("/static/app.js")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("/api/chat", resp.text)

    def test_health_endpoint_before_and_after_lazy_embed_load(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["titles_indexed"], 3000)
        self.assertIn("embedding_loaded", data)

        # Trigger first vibe search and verify embedding model is now loaded lazily
        chat_resp = self.client.post("/api/chat", json={"query": "light Hindi comedy"})
        self.assertEqual(chat_resp.status_code, 200)
        after = self.client.get("/api/health").json()
        self.assertTrue(after["pipeline_ready"])
        self.assertTrue(after["embedding_loaded"])

    def test_chat_endpoint_returns_cards_with_all_fields(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={
                "query": "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreaterEqual(len(data["cards"]), 1)
        self.assertLessEqual(len(data["cards"]), 5)

        card = data["cards"][0]
        for key in (
            "title_id",
            "title",
            "type",
            "release_year",
            "language",
            "rating",
            "certification_in",
            "hook",
            "why_it_matches",
            "where_to_watch",
            "tmdb_url",
        ):
            self.assertIn(key, card)
        self.assertTrue(all(w["as_of"] for w in card["where_to_watch"]))

    def test_chat_endpoint_enforces_guardrails_and_relaxation(self) -> None:
        piracy = self.client.post(
            "/api/chat", json={"query": "Where can I torrent Drishyam?"}
        )
        self.assertEqual(piracy.status_code, 200)
        self.assertEqual(piracy.json()["status"], "blocked_piracy")
        self.assertEqual(len(piracy.json()["cards"]), 1)

        off_topic = self.client.post(
            "/api/chat", json={"query": "Write a Python script to sort a list"}
        )
        self.assertEqual(off_topic.status_code, 200)
        self.assertEqual(off_topic.json()["status"], "blocked_off_topic")
        self.assertEqual(off_topic.json()["cards"], [])

        no_match = self.client.post(
            "/api/chat",
            json={"query": "French series under 30 minutes free on aha from 1950s"},
        )
        self.assertEqual(no_match.status_code, 200)
        self.assertEqual(no_match.json()["status"], "no_matches")
        self.assertGreaterEqual(len(no_match.json()["relaxation_suggestions"]), 1)


if __name__ == "__main__":
    unittest.main()
