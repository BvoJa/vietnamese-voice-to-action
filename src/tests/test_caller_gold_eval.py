"""Gold-focus eval uses the Caller backend only and does not truncate five-app gold."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from eval_caller_gold_val200 import make_agent
from lifemate.catalog import Catalog
from lifemate.data import Sample, prepare_sample


class CallerGoldEvalTests(unittest.TestCase):
    def test_gold_focus_keeps_all_five_apps_without_backend_call(self):
        catalog = Catalog.from_dict({"apps": [
            {"id": app, "tools": [{"name": app + ".read", "kind": "read", "parameters": {}}]}
            for app in ("one", "two", "three", "four", "five")]})
        class Backend:
            def complete(self, *args):
                raise AssertionError("Gold focus must not call model Planner")
        backend = Backend()
        agent = make_agent(backend, catalog, top_k=5)
        sample = Sample(raw={"id": "test", "audio_text": "test", "context": {
            "installed_apps": {app: {} for app in catalog.apps}}, "label": {"tool_calls": [
                {"name": app + ".read", "arguments": {}} for app in catalog.apps]}}, split="train")
        plan = agent.planner.plan(prepare_sample(sample))
        self.assertEqual(plan.apps, sample.gold_apps)
        self.assertEqual(len(plan.apps), 5)
        self.assertIs(agent.caller.backend, backend)
        self.assertEqual(agent.caller.schema_style, "ts")
        self.assertEqual(agent.caller.max_new_tokens, 160)
        self.assertEqual(agent.config.max_reprompts, 2)

    def test_asr_replaces_gold_current_and_history_without_mutating_labels(self):
        from eval_caller_gold_val200 import with_asr_text
        sample = Sample(raw={"id": "test", "audio_text": "gold current", "history": [
            {"role": "user", "text": "gold history", "audio_text": "gold history"},
            {"role": "assistant", "text": "keep assistant", "tool_results": [{"ok": True}]}],
            "label": {"tool_calls": []}}, split="train")
        replaced = with_asr_text(sample, {"current": "asr current", "history": ["asr history"]})
        prepared = prepare_sample(replaced)
        self.assertEqual(prepared.request_text, "asr current")
        self.assertEqual(prepared.history[0]["text"], "asr history")
        self.assertEqual(prepared.history[0]["audio_text"], "asr history")
        self.assertEqual(prepared.history[1]["text"], "keep assistant")
        self.assertEqual(sample.audio_text, "gold current")
        self.assertEqual(sample.history[0]["text"], "gold history")
        self.assertEqual(replaced.gold_calls, sample.gold_calls)
        for mapping in ({"current": "", "history": ["asr"]}, {"current": "asr", "history": []}):
            with self.assertRaises(ValueError):
                with_asr_text(sample, mapping)

    def test_learned_planner_uses_base_and_caller_keeps_adapter_backend(self):
        from lifemate.llm import AdapterView
        catalog = Catalog.from_dict({"apps": []})
        backend = object()
        agent = make_agent(backend, catalog, top_k=4, planner_mode="model")
        self.assertIsInstance(agent.planner.backend, AdapterView)
        self.assertFalse(agent.planner.backend.enabled)
        self.assertIs(agent.caller.backend, backend)
