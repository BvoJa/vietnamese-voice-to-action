from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import predict_public_test as runner


class PublicPipelineTests(unittest.TestCase):
    def test_cached_planner_keeps_order_and_rejects_uninstalled_apps(self):
        from types import SimpleNamespace
        prepared = SimpleNamespace(id="public_1", sample=SimpleNamespace(installed_apps={"sms": {}, "contacts": {}}))
        cache = {"public_1": {"apps": ["contacts", "sms"], "parsed": True, "fallback": False}}
        planner = runner.CachedPlanner(cache)
        self.assertEqual(planner.plan(prepared).apps, ["contacts", "sms"])
        cache["public_1"]["apps"] = ["banking"]
        with self.assertRaises(AssertionError):
            planner.plan(prepared)

    def test_planner_wrapper_mapping_preserves_caller_keys(self):
        caller = "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight"
        planner = caller.replace("model.layers", "model.language_model.layers")
        self.assertEqual(runner.planner_inference_key(planner), caller)
        self.assertEqual(runner.planner_inference_key(caller), caller)

    def test_four_shards_cover_every_sample_once(self):
        ids = [f"public_{i:04d}" for i in range(634)]
        shards = [runner.shard_ids(ids, rank) for rank in range(4)]
        self.assertEqual([len(s) for s in shards], [159, 159, 158, 158])
        self.assertEqual(len(set(sum(shards, []))), 634)
        self.assertEqual(set(sum(shards, [])), set(ids))
        with self.assertRaises(ValueError):
            runner.shard_ids(ids, 4)

    def test_stages_activate_only_their_adapter(self):
        class Model:
            def set_adapter(self, name): self.active_adapters = [name]
            def eval(self): pass
        class Backend:
            model = Model()
            def complete(self, messages, settings): return self.model.active_adapters
        backend = Backend()
        planner = runner.NamedAdapterBackend(backend, "planner")
        caller = runner.NamedAdapterBackend(backend, "default")
        self.assertEqual(planner.complete([], None), ["planner"])
        self.assertEqual(caller.complete([], None), ["default"])
        self.assertEqual(planner.complete([], None), ["planner"])

    def test_submission_replays_calls_and_rejects_wrong_state(self):
        class Env:
            def __init__(self): self.calls = []
            def call(self, name, arguments): self.calls.append(dict(name=name, arguments=arguments))
            def get_tool_calls(self): return self.calls
            def get_state_hash(self): return "a" * 64
        row = {"id": "public_0001", "tool_calls": [{"name": "alarm.list", "arguments": {}}],
               "state_hash": "a" * 64}
        with patch.object(runner, "make_tool_env", side_effect=lambda *args: Env()):
            runner.validate_submission([row], [row["id"]], Path("unused"))
            with self.assertRaises(AssertionError):
                runner.validate_submission([{**row, "state_hash": "b" * 64}], [row["id"]], Path("unused"))
            with self.assertRaises(AssertionError):
                runner.validate_submission([row, row], [row["id"]], Path("unused"))


if __name__ == "__main__":
    unittest.main()
