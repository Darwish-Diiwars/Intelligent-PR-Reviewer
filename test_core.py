import json, os, unittest
os.environ["LLM_PROVIDER"] = "mock"
from app.diffutil import parse_diff, number_diff, match_path
from app.reviewer import review_pr
from app.llm import parse_json
from eval.checker import check_all
from eval.metrics import cohens_kappa, bootstrap_ci, location_recall, best_similarity
from eval.labels import item_key

PR = [json.loads(l) for l in open("data/sample_prs.jsonl")][0]


class T(unittest.TestCase):
    def test_parse_diff_lines(self):
        info = parse_diff(PR["diff"])
        self.assertIn("src/users.py", info)
        self.assertIn(14, info["src/users.py"]["added"])      # the SQL concat line
        self.assertIn(10, info["src/users.py"]["new_lines"])   # first context line
        self.assertNotIn(500, info["src/users.py"]["new_lines"])

    def test_number_diff_has_line_numbers(self):
        nd = number_diff(PR["diff"])
        self.assertIn("=== FILE: src/users.py ===", nd)
        self.assertIn("L14: +    query", nd)

    def test_match_path(self):
        self.assertEqual(match_path("users.py", ["src/users.py"]), "src/users.py")
        self.assertEqual(match_path("a/src/users.py", ["src/users.py"]), "src/users.py")
        self.assertIsNone(match_path("nope.py", ["src/users.py"]))

    def test_checker_flags_hallucinations(self):
        cs = [{"file": "src/users.py", "line": 14, "comment": "Use params instead of `query` concat"},
              {"file": "src/ghost.py", "line": 3, "comment": "bad"},
              {"file": "src/users.py", "line": 900, "comment": "bad"},
              {"file": "src/users.py", "line": 14, "comment": "`totally_made_up()` is wrong"}]
        r = check_all(cs, PR["diff"])
        self.assertEqual([x["auto"]["auto_hallucinated"] for x in r], [False, True, True, True])
        self.assertIn("file_not_in_diff", r[1]["auto"]["reasons"])
        self.assertIn("line_not_in_diff", r[2]["auto"]["reasons"])
        self.assertIn("identifier_not_found", r[3]["auto"]["reasons"])

    def test_variants_A_B_C_with_mock(self):
        a = review_pr(PR, "A"); b = review_pr(PR, "B"); c = review_pr(PR, "C")
        self.assertEqual(len(a["comments"]), 2); self.assertFalse(a["context_used"])
        self.assertTrue(b["context_used"])
        self.assertEqual(len(c["comments"]), 1)          # validator drops the ghost-file comment
        self.assertEqual(len(c["dropped"]), 1)
        with self.assertRaises(ValueError):
            review_pr(PR, "Z")

    def test_parse_json_robust(self):
        self.assertEqual(parse_json('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Sure! Here: {"a": {"b": 2}} done'), {"a": {"b": 2}})

    def test_metrics(self):
        self.assertAlmostEqual(cohens_kappa(list("aabb"), list("aabb")), 1.0)
        self.assertLess(cohens_kappa(list("aabb"), list("abab")), 0.5)
        est, lo, hi = bootstrap_ci([[1, 0], [0, 0], [1, 1]])
        self.assertTrue(lo <= est <= hi)
        hit, tot = location_recall([{"file": "src/users.py", "line": 14}], [{"file": "src/users.py", "line": 15}], ["src/users.py"])
        self.assertEqual((hit, tot), (1, 1))
        self.assertGreater(best_similarity([{"text": "sql injection concatenation"}], [{"comment": "possible SQL injection via concatenation"}])[0], 0.2)

    def test_item_key_stable(self):
        self.assertEqual(item_key("p", "f", 1, "A  b"), item_key("p", "f", 1, "a b"))


if __name__ == "__main__":
    unittest.main()
