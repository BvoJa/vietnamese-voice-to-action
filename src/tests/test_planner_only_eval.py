"""Planner-only evaluation neither calls Caller nor executes tools."""
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from eval_planner_val200 import compare_apps, evaluate_one
from lifemate.catalog import Catalog
from lifemate.data import Sample
from lifemate.llm import ScriptedBackend
from lifemate.planner import Planner


class PlannerOnlyEvalTests(unittest.TestCase):
    def test_metrics_distinguish_coverage_and_exact_sets(self):
        row = compare_apps(['one', 'extra'], ['one', 'missing'])
        self.assertEqual(row['missing_apps'], ['missing'])
        self.assertEqual(row['extra_apps'], ['extra'])
        self.assertEqual(row['f1'], .5)
        self.assertFalse(row['gold_covered'])
        self.assertTrue(compare_apps([], [])['exact'])
        self.assertEqual(compare_apps([], [])['f1'], 1)
        self.assertTrue(compare_apps(['one'], [])['gold_covered'])
        self.assertFalse(compare_apps(['one'], [])['exact'])

    def test_one_planner_generation_per_sample(self):
        catalog = Catalog.from_dict({'apps': [{'id': 'demo', 'tools': [{'name': 'demo.read', 'parameters': {}}]}]})
        class Backend:
            calls = 0
            def complete(self, messages, settings):
                self.calls += 1
                assert messages[0]['content'].startswith('You are the planning stage')
                return '{"apps":["demo"]}'
        backend = Backend()
        planner = Planner(backend, catalog, top_k=4, max_new_tokens=96)
        sample = Sample(raw={'id':'test', 'audio_text':'read', 'context':{'installed_apps':{'demo':{}}},
                             'label':{'tool_calls':[{'name':'demo.read','arguments':{}}]}},split='train')
        row = evaluate_one(planner, sample)
        self.assertEqual(backend.calls, 1)
        self.assertTrue(row['exact'])
        self.assertEqual(row['raw_output'], '{"apps":["demo"]}')
