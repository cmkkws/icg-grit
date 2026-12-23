import unittest
from types import SimpleNamespace
import numpy as np
from search import queries, retrieve, ROLES

CASE = dict(outcome="pain", timepoint="6 months", arm_1_name="drug", arm_2_name="placebo")
def chunk(key, text):
    return SimpleNamespace(chunk_id=key, search_text=text, payload_text=text,
                           node_ids=[key], order_index=0, kind="prose")

PAPER = [chunk(k, text) for k, text in ROLES.items()]


class Encoder:
    def encode_docs(self, docs):
        return np.eye(len(docs))

    def encode_queries(self, qs):
        return np.eye(len(qs))


class Cross:
    def score_pairs(self, query, docs):
        return [float(query.startswith(d)) for d in docs]


class RetrievalTest(unittest.TestCase):
    def test_no_gold(self):
        hidden = dict(CASE, design="SECRET", question_text="SECRET", gold_arms=["SECRET"],
                      within_person_paired=True, review_mode_label="SECRET")
        self.assertEqual(queries(hidden), queries(CASE))
        yun = dict(task="C", intervention="drug", comparator="placebo", outcome="pain",
                   original="SECRET", row={"answer":"SECRET"})
        self.assertNotIn("SECRET", str(queries(yun)))
        self.assertIn("6 months", queries(CASE)["time"])

    def test_roles(self):
        for mode in ("bm25", "medcpt", "hybrid"):
            r = retrieve(PAPER, CASE, 5, 5, mode, (Encoder(), Cross()))
            self.assertEqual({h["id"] for h in r["hits"]}, set(ROLES))
            for role in ROLES:
                self.assertEqual(r["rankings"][role][0]["id"], role)

    def test_unavailable_fields(self):
        self.assertNotIn("None", str(queries(dict(CASE, timepoint=None, arm_1_name=None))))
        with self.assertRaises(ValueError):
            queries(dict(CASE, intervention="a", comparator="b"))
        with self.assertRaises(ValueError):
            retrieve(PAPER, CASE, 5, 5, "medcpt")

    def test_single_dense_fallback(self):
        class One(Encoder):
            def encode_queries(self, qs):
                return np.ones((len(qs), 1))
        r = retrieve([chunk("a", "xylophone")], CASE, 5, 5, "hybrid", (One(), Cross()))
        self.assertEqual(len(r["hits"]), 1)
        self.assertEqual(r["empty_roles"], [])

    def test_nonfinite(self):
        class Bad(Cross):
            def score_pairs(self, query, docs):
                return [float("nan")] * len(docs)
        with self.assertRaises(ValueError):
            retrieve(PAPER, CASE, 5, 5, "hybrid", (Encoder(), Bad()))

    def test_dedup_without_trimming(self):
        body = "randomized " + "pain " * 2000 + "final sentence"
        r = retrieve([chunk("one", body)], CASE, 5, 20, "bm25")
        self.assertEqual(len(r["hits"]), 1)
        self.assertEqual(r["hits"][0]["text"], body)
        self.assertEqual(set(r["hits"][0]["ranks"]), set(ROLES))

    def test_zero_hits(self):
        r = retrieve([chunk("one", "xylophone")], CASE, 5, 20, "bm25")
        self.assertEqual(r["hits"], [])
        self.assertEqual(r["empty_roles"], list(ROLES))

    def test_bounds(self):
        for chunks, k, pool in [(PAPER,4,10),(PAPER,10,5),([],5,5),(PAPER*2,5,5)]:
            with self.assertRaises(ValueError):
                retrieve(chunks, CASE, k, pool, "bm25")

    def test_determinism(self):
        paper = [chunk(str(i),"pain") for i in range(21)]
        result = retrieve(paper, CASE, 5, 10, "bm25")
        self.assertEqual(result, retrieve(paper[::-1], CASE, 5, 10, "bm25"))
        self.assertEqual(len(result["hits"]), 5)


if __name__ == "__main__":
    unittest.main()
