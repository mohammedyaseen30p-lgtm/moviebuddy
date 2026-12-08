"""Phase 5 Groq generation, prompt grounding, and .env configuration tests."""

import json
import os
import unittest
from types import SimpleNamespace

from src.app.generator import MovieBuddyGenerator
from src.app.prompts import MOVIE_BUDDY_SYSTEM_PROMPT, build_generation_payload
from src.retrieval.retriever import MovieBuddyRetriever


class _MockCompletions:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        content = self._handler(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _MockGroqClient:
    def __init__(self, handler) -> None:
        self.completions = _MockCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)


class TestPhase5Generation(unittest.TestCase):
    """Verify Phase 5 env config, prompt grounding, card assembly, and fallbacks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = MovieBuddyRetriever()

    def test_env_settings_loaded_for_gpt_oss_20b(self) -> None:
        gen = MovieBuddyGenerator(client=_MockGroqClient(lambda _: "{}"))
        self.assertEqual(gen.model, "openai/gpt-oss-20b")
        self.assertAlmostEqual(gen.temperature, 0.2)
        self.assertEqual(gen.max_tokens, 500)
        self.assertEqual(gen.reasoning_effort, "low")
        self.assertEqual(os.getenv("SESSION_MODE"), "stateless")
        self.assertEqual(os.getenv("STORE_WATCH_HISTORY"), "false")

    def test_system_prompt_contains_retrieved_only_and_zero_match_rules(self) -> None:
        self.assertIn("RETRIEVED-ONLY", MOVIE_BUDDY_SYSTEM_PROMPT)
        self.assertIn("ZERO MATCHES", MOVIE_BUDDY_SYSTEM_PROMPT)
        self.assertIn("NO SPOILERS", MOVIE_BUDDY_SYSTEM_PROMPT)
        self.assertIn("Unknown", MOVIE_BUDDY_SYSTEM_PROMPT)

    def test_scenario_1_grounded_generation_and_hallucination_filtering(self) -> None:
        retrieval = self.retriever.retrieve(
            "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch",
            top_k=5,
        )
        self.assertEqual(retrieval.status, "ok")

        first_id = retrieval.picks[0].title_id

        def fake_groq(kwargs):
            # Verify temperature, max_completion_tokens, and model passed to Groq
            self.assertEqual(kwargs["model"], "openai/gpt-oss-20b")
            self.assertAlmostEqual(kwargs["temperature"], 0.2)
            self.assertEqual(kwargs["max_completion_tokens"], 500)
            self.assertEqual(kwargs["reasoning_effort"], "low")
            return json.dumps(
                {
                    "message": "Here are light, free-to-watch picks matching your vibe.",
                    "picks": [
                        {
                            "title_id": first_id,
                            "why_it_matches": "A warm, lighthearted story with free streaming in India.",
                        },
                        {
                            "title_id": "m_9999999_FAKE",
                            "why_it_matches": "Hallucinated movie outside dataset.",
                        },
                    ],
                }
            )

        gen = MovieBuddyGenerator(client=_MockGroqClient(fake_groq))
        out = gen.generate(retrieval)

        self.assertEqual(out.status, "ok")
        self.assertFalse(out.used_fallback)
        self.assertEqual(len(out.cards), len(retrieval.picks))
        returned_ids = {c.title_id for c in out.cards}
        self.assertNotIn("m_9999999_FAKE", returned_ids)
        self.assertEqual(
            out.cards[0].why_it_matches,
            "A warm, lighthearted story with free streaming in India.",
        )
        # Verify factual fields came deterministically from dataset
        self.assertEqual(out.cards[0].title, retrieval.picks[0].display["title"])
        self.assertEqual(out.cards[0].tmdb_url, retrieval.picks[0].display["tmdb_url"])
        self.assertTrue(all(w["as_of"] for w in out.cards[0].where_to_watch))

    def test_scenario_2_no_matches_explicitly_states_and_suggests_relaxation(self) -> None:
        retrieval = self.retriever.retrieve(
            "French series under 30 minutes free on aha from 1950s"
        )
        self.assertEqual(retrieval.status, "no_matches")

        def fake_groq(kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            self.assertEqual(payload["RETRIEVED_RESULTS"], [])
            return json.dumps(
                {
                    "message": "Nothing in our 3,000-title dataset matches all those filters. Try relaxing the platform or era.",
                    "picks": [],
                }
            )

        gen = MovieBuddyGenerator(client=_MockGroqClient(fake_groq))
        out = gen.generate(retrieval)
        self.assertEqual(out.status, "no_matches")
        self.assertEqual(out.cards, [])
        self.assertGreaterEqual(len(out.relaxation_suggestions), 1)
        self.assertIn("Nothing", out.message)

    def test_missing_key_or_429_graceful_fallback(self) -> None:
        retrieval = self.retriever.retrieve("More like Iron Man", top_k=5)

        def fail_429(_kwargs):
            raise RuntimeError("429 Too Many Requests")

        gen = MovieBuddyGenerator(client=_MockGroqClient(fail_429))
        out = gen.generate(retrieval)
        self.assertEqual(out.status, "ok")
        self.assertTrue(out.used_fallback)
        self.assertIn("429", out.fallback_reason)
        self.assertEqual(len(out.cards), 5)
        self.assertTrue(all(c.why_it_matches for c in out.cards))


if __name__ == "__main__":
    unittest.main()
