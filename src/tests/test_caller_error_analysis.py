"""Scorer-consistent matching and structural diff checks for error exports."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from analyze_caller_eval import differences, exact_pairs
from lifemate.catalog import Catalog


class CallerErrorAnalysisTests(unittest.TestCase):
    def test_matching_does_not_reuse_duplicate_gold_calls(self):
        catalog = Catalog.from_dict({"apps": []})
        a = {"name": "demo.read", "arguments": {"id": "one"}}
        b = {"name": "demo.read", "arguments": {"id": "two"}}
        self.assertEqual(len(exact_pairs([a, a, b], [a, b], catalog)), 2)
        self.assertEqual(len(exact_pairs([a, b], [b, a], catalog)), 2)
        self.assertEqual(exact_pairs([a], [b], catalog), [])

    def test_diff_distinguishes_missing_field_from_explicit_null(self):
        d = differences({"x": None, "y": [1]}, {"y": [2]})
        self.assertEqual(d[0]["path"], "$.x")
        self.assertTrue(d[0]["gold_present"])
        self.assertFalse(d[0]["predicted_present"])
        self.assertEqual(d[1], {"path": "$.y[0]", "gold": 1, "predicted": 2})
        self.assertEqual(differences({"x": True}, {"x": 1})[0]["path"], "$.x")
        self.assertEqual(differences({"a": [1, 2]}, {"a": [1, 2]}), [])
