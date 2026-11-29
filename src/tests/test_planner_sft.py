"""Planner-only targets, completion masking, dataset holdout and adapter routing."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from build_planner_dataset import build_dataset
import lifemate_val100_dual_gpu as dual
from lifemate import cli
from lifemate.data import prepare_sample
from lifemate.llm import AdapterView, GenerationSettings, ScriptedBackend, TransformersBackend
from lifemate.prompts import caller_messages, planner_messages
from lifemate.resolvers import ToolRecord
from lifemate.sft import build_examples
from test_lifemate import _catalog, _sample


class PlannerSFTTests(unittest.TestCase):
    def test_caller_sft_matches_runtime_typescript_prompts_and_keeps_json_targets(self):
        catalog = _catalog()
        call = {"name": "demo.do", "arguments": {"x": "value"}}
        result = {"ok": True, "value": "saved"}
        sample = _sample("caller_ts", {"tool_calls": [call], "tool_results": [result]})
        prepared = prepare_sample(sample)
        examples = build_examples(catalog, [sample], tasks=("caller",))
        dsl_examples = build_examples(catalog, [sample], tasks=("caller",), schema_style="dsl")
        trace = [ToolRecord(tool=call["name"], arguments=call["arguments"], result=result, step=1)]
        self.assertEqual(len(examples), 2)
        for index, example in enumerate(examples):
            self.assertEqual(example.messages, caller_messages(
                prepared, catalog, ["demo"], trace if index else [], step=index, max_steps=10,
            ))
            self.assertIn("declare const tools: {", example.messages[1]["content"])
            self.assertEqual(example.target, dsl_examples[index].target)
        self.assertEqual(json.loads(examples[0].target), {
            "action": "call", "tool": "demo.do", "arguments": {"x": "value"},
        })
        self.assertEqual(json.loads(examples[1].target), {"action": "finish"})

    def test_planner_targets_match_runtime_and_handle_ask_and_empty(self):
        catalog = _catalog()
        samples = [
            _sample("empty"),
            _sample("ask", {"tool_calls": [{
                "name": "sys.ask_missing_info",
                "arguments": {"tool_name": "demo.do", "params": ["x"]},
            }]}),
            _sample("many", {"tool_calls": [
                {"name": f"{app}.do"} for app in ["demo", "demo", "a", "b", "c", "d", "e"]
            ]}),
        ]
        examples = build_examples(catalog, samples, tasks=("planner",), top_k=5)
        self.assertEqual(len(examples), len(samples))
        self.assertEqual([json.loads(ex.target)["apps"] for ex in examples], [
            [], ["demo"], ["demo", "a", "b", "c", "d"],
        ])
        for sample, example in zip(samples, examples):
            self.assertEqual(example.task, "planner")
            self.assertEqual(example.step, 0)
            self.assertEqual(example.messages, planner_messages(prepare_sample(sample), catalog, top_k=5))

    def test_completion_mask_and_length_limit_without_torch(self):
        # Load just the encoder; tensor construction is an identity stub here.
        tree = ast.parse((PROJECT / "scripts/train_planner_only.py").read_text())
        selected = [node for node in tree.body if getattr(node, "name", "") in {
            "EncodedExample", "encode_planner_example",
        }]
        namespace = {
            "__name__": __name__, "dataclass": dataclass,
            "torch": SimpleNamespace(Tensor=list, long=int, tensor=lambda values, **_: values,
                                     arange=lambda start, end, **_: list(range(start, end))),
        }
        exec(compile(ast.Module(body=selected, type_ignores=[]), "encoder", "exec"), namespace)

        class Tokenizer:
            eos_token = "!"

            def apply_chat_template(self, messages, **kwargs):
                self.kwargs = kwargs
                return "prompt:"

            def encode(self, text, **kwargs):
                return list(text.encode())

        tokenizer = Tokenizer()
        example = SimpleNamespace(messages=[], target='{"apps":[]}')
        encode = namespace["encode_planner_example"]
        encoded = encode(example, tokenizer, 100)
        self.assertEqual(encoded.labels[:7], [-100] * 7)
        self.assertEqual(encoded.labels[7:], list((example.target + "!").encode()))
        self.assertEqual(encoded.keep_indices[0], 6)
        self.assertFalse(tokenizer.kwargs["enable_thinking"])
        self.assertIsNotNone(encode(example, tokenizer, len(encoded.input_ids)))
        self.assertIsNone(encode(example, tokenizer, len(encoded.input_ids) - 1))

    def test_dataset_holdout_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            (root / "train").mkdir(parents=True)
            raw = [_sample(str(index)).raw for index in range(102)]
            (root / "train/train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in raw))
            (root / "train/train_tools_catalog.json").write_text('{"apps":[]}')
            ids_file = Path(directory) / "ids.txt"
            ids_file.write_text("".join(str(index) + "\n" for index in range(100)))
            (root / "train/zaic_tools").mkdir()
            (root / "train/zaic_tools/__init__.py").write_text("")
            for index in range(102):
                state = root / "train/train_environment" / str(index)
                state.mkdir(parents=True)
                (state / "state.json").write_text("{}")
            out = Path(directory) / "bundle"
            manifest = build_dataset(root, out, ids_file)
            self.assertEqual(manifest["counts"], {"train": 2, "validation": 100})
            train = [json.loads(line) for line in (out / "planner_train.jsonl").read_text().splitlines()]
            self.assertEqual({row["sample_id"] for row in train}, {"100", "101"})
            self.assertTrue(all(row["task"] == "planner" for row in train))
            states = out / "train+public_test/train/train_environment"
            self.assertEqual({path.name for path in states.iterdir()}, {str(index) for index in range(100)})
            for name, expected in manifest["files_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), expected)
            ids_file.write_text("".join(str(index) + "\n" for index in range(99)) + "100\n")
            build_dataset(root, out, ids_file)
            self.assertEqual({path.name for path in states.iterdir()}, {str(index) for index in range(99)} | {"100"})
            ids_file.write_text("unknown\n")
            with self.assertRaises(ValueError):
                build_dataset(root, out, ids_file)

    def test_spawned_workers_do_not_copy_source_again(self):
        source = (PROJECT / "scripts/train_planner_only.py").read_text()
        bootstrap = compile(source.split("import torch  # noqa: E402")[0], "bootstrap", "exec")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "input/lifemate"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("# lifemate\n")
            (package / "sft.py").write_text("# sft\n")
            other = root / "input/zaic_tools"
            other.mkdir()
            (other / "__init__.py").write_text("# tool environment\n")
            env = {"LIFEMATE_SRC": str(root / "input"), "LIFEMATE_WORK": str(root / "work")}
            with patch.dict(os.environ, env), patch.object(sys, "path", list(sys.path)):
                exec(bootstrap, {"__name__": "__main__"})
                self.assertEqual((root / "work/code/lifemate/__init__.py").read_text(), "# lifemate\n")
                with patch.object(shutil, "copy2", side_effect=AssertionError("worker recopied source")):
                    exec(bootstrap, {"__name__": "__mp_main__"})

    def test_adapter_is_disabled_only_inside_caller_and_restored_on_error(self):
        state = {"enabled": True}

        @contextlib.contextmanager
        def disable_adapter():
            state["enabled"] = False
            try:
                yield
            finally:
                state["enabled"] = True

        backend = TransformersBackend.__new__(TransformersBackend)
        backend._peft_model = SimpleNamespace(disable_adapter=disable_adapter)
        backend._complete = lambda *_: str(state["enabled"])
        caller = AdapterView(backend, enabled=False)
        settings = GenerationSettings()
        self.assertEqual(backend.complete([], settings), "True")
        self.assertEqual(caller.complete([], settings), "False")
        self.assertEqual(backend.complete([], settings), "True")
        with patch.object(backend, "_complete", side_effect=RuntimeError("generation failed")):
            with self.assertRaises(RuntimeError):
                caller.complete([], settings)
        self.assertTrue(state["enabled"])
        self.assertEqual(AdapterView(ScriptedBackend(["ok"]), False).complete([], settings), "ok")

    def test_cli_routes_planner_adapter_and_base_caller(self):
        backend = ScriptedBackend([])
        for planner_only in (False, True):
            argv = ["eval", "--quiet", "--adapter", "planner_adapter"]
            if planner_only:
                argv.append("--planner-only-adapter")
            args = cli.build_parser().parse_args(argv)
            with patch.object(cli, "_build_backend", return_value=backend), \
                    patch.object(cli, "Planner") as planner, patch.object(cli, "Caller") as caller:
                cli._run_samples(args, [], Path("."), "train", _catalog(), None)
            self.assertIs(planner.call_args.args[0], backend)
            caller_backend = caller.call_args.args[0]
            if planner_only:
                self.assertIs(caller_backend.backend, backend)
                self.assertFalse(caller_backend.enabled)
            else:
                self.assertIs(caller_backend, backend)

    def test_eval_uses_adapter_only_for_planner(self):
        with patch.object(dual, "ADAPTER", "/adapter"), patch.object(dual.subprocess, "Popen") as process, \
                patch.object(dual, "Thread"):
            dual.run_shard(Path("/data"), Path("/code"), "gpu1", 1, Path("/ids"), "/model")
        command = process.call_args.args[0]
        self.assertEqual(command[command.index("--adapter") + 1], "/adapter")
        self.assertIn("--planner-only-adapter", command)
        self.assertEqual(process.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1")

    def test_eval_shards_and_call_weighted_coverage(self):
        ids = [str(index) for index in range(100)]
        shards = dual.split_ids(ids, 2)
        self.assertEqual([len(shard) for shard in shards], [50, 50])
        self.assertFalse(set(shards[0]) & set(shards[1]))
        self.assertEqual(set(shards[0] + shards[1]), set(ids))
        reports = []
        for index, gold_count in enumerate((1, 3)):
            reports.append({
                "n": 1, "planner_call_coverage": 1.0 if index == 0 else 0.0,
                "details": [{"id": str(index), "gold": gold_count, "score": 0.0,
                             "predicted": 0, "matched": 0, "hash_ok": False, "empty_gold": False}],
                "timing": {"total_seconds": 1, "mean_seconds": 1, "max_seconds": 1},
            })
        merged = dual.merge_reports(reports, ["0", "1"], "/model")
        self.assertEqual(merged["planner_call_coverage"], 0.25)
        with self.assertRaises(AssertionError):
            dual.merge_reports([reports[0], reports[0]], ["0", "1"], "/model")


if __name__ == "__main__":
    unittest.main()
