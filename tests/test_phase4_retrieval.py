"""Phase 4 hybrid retrieval and query parsing tests."""

import unittest

from src.retrieval.query_parser import parse_query
from src.retrieval.retriever import MovieBuddyRetriever


class TestPhase4Retrieval(unittest.TestCase):
    """Validate query parsing, hybrid retrieval, 'more like', and edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = MovieBuddyRetriever()

    def test_parse_multi_filter_query(self) -> None:
        pq = parse_query(
            "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"
        )
        self.assertEqual(pq.languages, ["Kannada", "Hindi"])
        self.assertEqual(pq.intensity, "Light")
        self.assertEqual(pq.max_runtime_min, 120)
        self.assertTrue(pq.free_to_watch)

    def test_multi_filter_retrieval_returns_valid_top_5(self) -> None:
        res = self.retriever.retrieve(
            "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"
        )
        self.assertEqual(res.status, "ok")
        self.assertGreaterEqual(len(res.picks), 1)
        self.assertLessEqual(len(res.picks), 5)

        for pick in res.picks:
            d = pick.display
            self.assertIn(d["language"], {"Kannada", "Hindi"})
            self.assertEqual(d["intensity"], "Light")
            self.assertLessEqual(d["runtime_min"], 120)
            self.assertTrue(d["free_to_watch"])
            self.assertGreater(pick.final_score, 0.0)

    def test_more_like_excludes_seed_title(self) -> None:
        res = self.retriever.retrieve("More like Iron Man")
        self.assertEqual(res.status, "ok")
        self.assertIsNotNone(res.anchor_title)
        self.assertEqual(res.anchor_title["title_id"], "m_1726")
        returned_ids = {p.title_id for p in res.picks}
        self.assertNotIn("m_1726", returned_ids)
        self.assertEqual(len(res.picks), 5)

    def test_more_like_missing_title_returns_anchor_not_found(self) -> None:
        res = self.retriever.retrieve("More like ZyxwvutNonexistentFilm999")
        self.assertEqual(res.status, "anchor_not_found")
        self.assertEqual(res.picks, [])

    def test_zero_match_returns_relaxation_suggestions(self) -> None:
        res = self.retriever.retrieve(
            "French series under 30 minutes free on aha from 1950s"
        )
        self.assertEqual(res.status, "no_matches")
        self.assertEqual(res.picks, [])
        self.assertGreaterEqual(len(res.relaxation_suggestions), 1)

    def test_kid_safe_excludes_unknown_certificates(self) -> None:
        res = self.retriever.retrieve("Light kid-safe Hindi family movie")
        self.assertEqual(res.status, "ok")
        for pick in res.picks:
            self.assertIn(pick.display["certification_in"], {"U", "U/A 7+"})

    def test_free_on_specific_platform_precision(self) -> None:
        res = self.retriever.retrieve("Comedy movie free on YouTube")
        self.assertEqual(res.status, "ok")
        for pick in res.picks:
            has_free_yt = any(
                w["platform_group"] == "YouTube"
                and w["access_type"] in {"Free", "Free with ads"}
                for w in pick.display["where_to_watch"]
            )
            self.assertTrue(has_free_yt)


if __name__ == "__main__":
    unittest.main()
