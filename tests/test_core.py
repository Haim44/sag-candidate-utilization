import unittest

from answer_method.run_sag2_cape_cta_ebc_joint_e2e_v1 import postprocess
from cape_sag.cape import FEATURE_NAMES, materialize_tail_reranking
from cape_sag.ranking import build_features, entity_links, score
from cape_sag.reader import answer_metrics, messages, parse_answer


class CoreTest(unittest.TestCase):
    def test_reranking_from_observable_traces(self):
        documents = {str(i): {"title": f"Title {i}", "text": "Background."} for i in range(11)}
        original = list(documents)[:10]
        alternate = ["10", *original[:9]]
        traces = [
            {"rank_event_ids": original, "score_top_event_ids": list(documents)},
            {"rank_event_ids": alternate},
            {"rank_event_ids": alternate},
        ]
        by_event, by_entity = entity_links([("0", "e1"), ("10", "e1")])
        rankings, candidates = build_features("What is the title?", traces, documents, by_event, by_entity)
        self.assertEqual(len(candidates), 11)
        self.assertEqual(len(candidates[0]["features"]), len(FEATURE_NAMES))

        class ProbabilityModel:
            def predict_proba(self, features):
                return [[0.05, 0.95] if row[1] == 1 else [0.95, 0.05] for row in features]

        moved = materialize_tail_reranking(original_top10=rankings[0], runtime_candidates=candidates,
                                           model=ProbabilityModel(), protect_top_n=0,
                                           minimum_promotion_probability=0, minimum_promotion_margin=0.1)
        self.assertEqual(moved["ranking"][0], "10")
        self.assertFalse(set(moved["ranking"]) - set(documents))
        self.assertEqual(score({event: event for event in documents}, moved["ranking"], {"10"})["r5"], 1)

    def test_local_reader(self):
        result = messages("Which city?", [("Paris", "Paris is the capital.")], "System prompt.")
        self.assertEqual(result[0]["content"], "System prompt.")
        self.assertIn("Wikipedia Title: Paris\nParis is the capital.", result[1]["content"])
        self.assertEqual(parse_answer("Reasoning\nAnswer: Paris"), "Paris")
        self.assertEqual(parse_answer("Paris"), "Paris")
        self.assertEqual(answer_metrics("the city of Paris", ["Paris"])["f1"], 0.5)
        self.assertEqual(answer_metrics("yes indeed", ["yes"], hotpot=True)["f1"], 0)

    def test_joint_disabled_keeps_anchor(self):
        silent = {"gain_model": {"coefficients": {}}, "harm_model": {"coefficients": {}},
                  "gain_threshold": 1.0, "harm_threshold": 0.0, "utility_threshold": 1.0}
        contexts = [[{"title": "Paris", "text": "Paris is the capital."}]] * 3
        result = postprocess("Lyon", "Which city is the capital?", ["Paris"] * 3, contexts,
                             [["p1"], ["p2"], ["p3"]], silent, silent)
        self.assertEqual(result["answer"], "Lyon")
        self.assertIn("cta_candidates", result)


if __name__ == "__main__":
    unittest.main()
