"""CPU checks for semantic alignment, actual trainer branches and runtime TS prompts."""
from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from lifemate import prompts
from lifemate.caller import Caller
from lifemate.catalog import Catalog, compact_tool_line_ts, render_tool_schema_ts
from lifemate.data import Sample, prepare_sample, read_ids, stratified_dev_ids
from lifemate.resolvers import ToolRecord
from lifemate.llm import ScriptedBackend
from lifemate.sft import SFTExample, build_examples, split_caller_samples
from lifemate.sft_loss import SemanticWeights, action_spans, build_loss_weights, causal_swce, target_token_weights, collate_sft_batch

try:
    import torch
except ImportError:
    torch = None


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(character) + 1 for character in text]

    def __call__(self, text, *, return_offsets_mapping=False, **kwargs):
        result = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages) + "\nassistant:"


class ByteTokenizer:
    eos_token_id = 256
    byte_decoder = {chr(i): i for i in range(256)}

    def __call__(self, text, *, return_offsets_mapping=False, **kwargs):
        if return_offsets_mapping:
            raise NotImplementedError("slow byte-BPE tokenizer")
        return {"input_ids": list(text.encode("utf-8"))}

    def convert_ids_to_tokens(self, ids):
        return [chr(index) for index in ids]


class SemanticAlignmentTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LIFEMATE_TEST_TOKENIZER"), "set LIFEMATE_TEST_TOKENIZER for real tokenizer verification")
    def test_real_qwen_tokenizer_preserves_exact_target_ids(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["LIFEMATE_TEST_TOKENIZER"], local_files_only=True)
        for action in (
            {"action": "call", "tool": "sms.send", "arguments": {"content": 'Xin chào Đặng: "test"\\\n', "nested": [1, True, None]}},
            {"action": "ask", "tool": "alarm.create", "params": ["time"]}, {"action": "finish"},
        ):
            target = compact(action)
            ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            original = list(ids)
            weights = build_loss_weights(target, ids, tokenizer, 13)
            self.assertEqual(ids, original)
            self.assertEqual(len(weights), 13 + len(ids))
            self.assertEqual(weights[:13], [0.0] * 13)
            self.assertEqual(weights[-1], 1.0)
            self.assertTrue(all(math.isfinite(w) and w > 0 for w in weights[13:]))

    def test_all_actions_unicode_nested_scalars_and_escaping(self):
        cases = [
            {"action": "call", "tool": "sms.send", "arguments": {
                "contact_id": "contact_01", "content": 'Xin chào: "Đặng"\\n\n',
                "nested": {"items": [True, None, -3, 1.25, "Tiếng Việt"], "empty": {}},
            }},
            {"action": "call", "tool": "sms.send", "arguments": {}},
            {"action": "ask", "tool": "alarm.create", "params": ["time"]},
            {"action": "finish"},
            {"action": "need_app", "app": "calendar"},
        ]
        tokenizer = CharacterTokenizer()
        for action in cases:
            with self.subTest(action=action):
                target = compact(action)
                ids = tokenizer(target)["input_ids"]
                weights = target_token_weights(target, ids, tokenizer)
                self.assertEqual(weights, target_token_weights(target, ids, tokenizer))
                self.assertEqual(len(weights), len(ids))
                self.assertTrue(all(math.isfinite(w) and w > 0 for w in weights))
                self.assertEqual(weights[0], 0.75)
                for span in action_spans(target):
                    self.assertEqual(weights[span.start:span.end], [getattr(SemanticWeights(), span.role)] * (span.end-span.start))
                sequence = build_loss_weights(target, ids + [0], tokenizer, 7)
                self.assertEqual(sequence[:7], [0.0] * 7)
                self.assertEqual(sequence[7:-1], weights)
                self.assertEqual(sequence[-1], 1.0)
        target = compact(cases[0])
        spans = action_spans(target)
        self.assertIn("argument_key", [s.role for s in spans if target[s.start:s.end] == "items"])
        self.assertIn("argument_value", [s.role for s in spans if target[s.start:s.end] == "null"])
        target = compact(cases[2])
        self.assertEqual([s.role for s in action_spans(target) if target[s.start:s.end] == "time"], ["argument_key"])

    def test_token_overlapping_quotes_and_action_uses_overlap_average(self):
        target = '{"action":"call"}'
        begin = target.index('"call"')
        end = begin + len('"call"')
        offsets = [(i, i + 1) for i in range(begin)] + [(begin, end)] + [(i, i + 1) for i in range(end, len(target))]

        def tokenizer(text, **kwargs):
            return {"input_ids": list(range(10, 10 + len(offsets))), "offset_mapping": offsets}

        ids = tokenizer(target)["input_ids"]
        weights = target_token_weights(target, ids, tokenizer)
        self.assertAlmostEqual(weights[begin], (4 * 2.0 + 2 * 0.75) / 6)

    def test_slow_byte_tokenizer_fallback_is_exact_for_vietnamese(self):
        target = compact({"action": "call", "tool": "sms.send", "arguments": {"content": "Đặng chào bạn"}})
        tokenizer = ByteTokenizer()
        ids = tokenizer(target)["input_ids"]
        weights = target_token_weights(target, ids, tokenizer)
        begin = target.encode().index("Đặng chào bạn".encode())
        self.assertEqual(weights[begin:begin + len("Đặng chào bạn".encode())], [2.0] * len("Đặng chào bạn".encode()))
        self.assertEqual(build_loss_weights(target, ids + [256], tokenizer, 3)[-1], 1.0)
        with self.assertRaisesRegex(ValueError, "exact gold JSON"):
            target_token_weights(target, [120] + ids[1:], tokenizer)

    def test_mismatched_ids_bad_offsets_and_unsupported_tokenizer_fail_closed(self):
        target = '{"action":"finish"}'
        tokenizer = CharacterTokenizer()
        ids = tokenizer(target)["input_ids"]
        with self.assertRaisesRegex(ValueError, "token IDs"):
            target_token_weights(target, list(reversed(ids)), tokenizer)

        def bad_offsets(text, **kwargs):
            return {"input_ids": ids, "offset_mapping": [(0, 0)] * len(ids)}

        with self.assertRaises(ValueError):
            target_token_weights(target, ids, bad_offsets)

        def no_offsets(text, **kwargs):
            raise NotImplementedError()

        with self.assertRaisesRegex(ValueError, "reliable offsets"):
            target_token_weights(target, ids, no_offsets)
        with self.assertRaises(ValueError):
            target_token_weights('{ "action": "finish" }', ids, tokenizer)
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                SemanticWeights(action=value)

    def test_actual_trainer_preprocessing_preserves_ids_masks_and_ce_mode(self):
        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        render = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "render")
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        encode = next(node for node in ast.walk(main) if isinstance(node, ast.For)
                      and isinstance(node.iter, ast.Name) and node.iter.id == "examples")
        code = compile(ast.Module(body=[render, encode], type_ignores=[]), "trainer preprocessing", "exec")
        tokenizer = CharacterTokenizer()
        target = '{"action":"finish"}'
        examples = [SFTExample(task, task, 0, [{"role": "user", "content": "declare const tools: {};"}], text)
                    for task, text in (("caller", target), ("planner", '{"apps":["demo"]}'))]
        for mode in ("ce", "swce"):
            namespace = dict(examples=examples, tokenizer=tokenizer, eos_id=0, MAX_LEN=1000, CALLER_MAX_LEN=4587,
                             CALLER_LOSS=mode, SEMANTIC_WEIGHTS=SemanticWeights(), build_loss_weights=build_loss_weights,
                             encoded=[], loss_weights_by_example=[], skipped=0, target_tokens=[], total_tokens=[])
            exec(code, namespace)
            for index, example in enumerate(examples):
                target = example.target
                prompt = namespace["render"](example.messages, tokenizer)
                expected_ids = prompt + tokenizer.encode(target) + [0]
                actual_ids, labels = namespace["encoded"][index]
                self.assertEqual(actual_ids, expected_ids)
                self.assertEqual(labels, [-100] * len(prompt) + tokenizer.encode(target) + [0])
                weights = namespace["loss_weights_by_example"][index]
                if mode == "swce" and example.task == "caller":
                    self.assertEqual(len(weights), len(labels))
                    self.assertTrue(all(weight == 0 for weight, label in zip(weights, labels) if label == -100))
                    self.assertEqual(weights[-1], 1.0)
                else:
                    self.assertIsNone(weights)
            # The non-Caller cap must not override the separate Caller cutoff.
            namespace.update(MAX_LEN=1, encoded=[], loss_weights_by_example=[], skipped=0,
                             target_tokens=[], total_tokens=[])
            exec(code, namespace)
            self.assertEqual(len(namespace["encoded"]), 1)
            self.assertEqual(namespace["skipped"], 1)
            prompt = namespace["render"](examples[0].messages, tokenizer)
            self.assertEqual(namespace["encoded"][0][0], prompt + tokenizer.encode(examples[0].target) + [0])
            self.assertEqual(namespace["encoded"][0][1][:len(prompt)], [-100] * len(prompt))
            if mode == "swce":
                self.assertEqual(len(namespace["loss_weights_by_example"][0]), len(namespace["encoded"][0][0]))
            prefix = "declare const tools: {};"
            overhead = len(namespace["render"]([{"content": prefix}], tokenizer)) + len(tokenizer.encode(examples[0].target)) + 1
            boundary_examples = [SFTExample("caller", str(length), 0,
                                           [{"content": prefix + "x" * (length - overhead)}], examples[0].target)
                                 for length in (4587, 4588)]
            namespace.update(examples=boundary_examples, encoded=[], loss_weights_by_example=[], skipped=0,
                             target_tokens=[], total_tokens=[])
            exec(code, namespace)
            self.assertEqual([len(ids) for ids, _ in namespace["encoded"]], [4587])
            self.assertEqual(namespace["skipped"], 1)
            self.assertEqual(namespace["encoded"][0][0][-1], tokenizer.eos_token_id)


@unittest.skipIf(torch is None, "PyTorch is needed for CPU loss and gradient verification")
class LossMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.labels = torch.tensor([[-100, -100, 4, 5, 2, 0]])
        self.weights = torch.tensor([[0, 0, 2.0, 0.75, 1.5, 1.0]])

    def test_causal_alignment_optimized_full_and_gradients(self):
        full = torch.randn(1, 6, 8, requires_grad=True)
        loss = causal_swce(full, self.labels, self.weights)
        expected_tokens = torch.nn.functional.cross_entropy(full[:, 1:5, :].reshape(-1, 8), self.labels[:, 2:].reshape(-1), reduction="none")
        expected = (expected_tokens * self.weights[:, 2:].reshape(-1)).sum() / self.weights.sum()
        torch.testing.assert_close(loss, expected)
        full_gradient = torch.autograd.grad(loss, full)[0]
        tail = full.detach()[:, -5:, :].clone().requires_grad_()
        tail_loss = causal_swce(tail, self.labels, self.weights, logits_to_keep=5)
        torch.testing.assert_close(loss, tail_loss)
        tail_gradient = torch.autograd.grad(tail_loss, tail)[0]
        torch.testing.assert_close(full_gradient[:, -5:, :], tail_gradient)
        self.assertTrue(torch.equal(full_gradient[:, :1, :], torch.zeros_like(full_gradient[:, :1, :])))
        self.assertTrue(torch.equal(tail_gradient[:, -1, :], torch.zeros_like(tail_gradient[:, -1, :])))
        self.assertGreater(float(full_gradient[:, 1, :].norm()), 0)
        self.assertGreater(float(full_gradient[:, 4, :].norm()), 0)

    def test_padding_has_zero_loss_and_zero_gradient(self):
        labels = torch.tensor([[-100, -100, 4, 0, -100, -100]])
        weights = torch.tensor([[0, 0, 2, 1, 0, 0]], dtype=torch.float32)
        logits = torch.randn(1, 6, 8, requires_grad=True)
        loss = causal_swce(logits, labels, weights)
        expected = torch.nn.functional.cross_entropy(logits[0, 1:3], labels[0, 2:4], reduction="none")
        torch.testing.assert_close(loss, (expected * torch.tensor([2, 1])).sum() / 3)
        loss.backward()
        self.assertEqual(float(logits.grad[:, 3:].abs().sum()), 0)
        with self.assertRaises(ValueError):
            causal_swce(logits, labels, weights[:, :-1])
        with self.assertRaises(ValueError):
            causal_swce(logits[:, -3:], labels, weights, logits_to_keep=3)

    def test_uniform_weights_reproduce_ce_and_batch_normalization_is_per_example(self):
        labels = torch.tensor([[-100, -100, 4, 5, 2, 0], [-100, -100, -100, -100, 1, 0]])
        logits = torch.randn(2, 6, 8)
        weights = (labels != -100).float()
        expected = torch.stack([
            torch.nn.functional.cross_entropy(logits[i, :-1].float(), labels[i, 1:], ignore_index=-100)
            for i in range(2)
        ]).mean()
        torch.testing.assert_close(causal_swce(logits, labels, weights), expected)
        for i in range(2):
            actual = causal_swce(logits[i:i+1], labels[i:i+1], weights[i:i+1])
            legacy = torch.nn.functional.cross_entropy(logits[i, :-1], labels[i, 1:], ignore_index=-100)
            torch.testing.assert_close(actual, legacy)

    def test_fp16_bf16_extreme_logits_are_finite_and_invalid_weights_rejected(self):
        for dtype in (torch.float16, torch.bfloat16):
            logits = (torch.randn(1, 6, 8) * 1000).to(dtype).requires_grad_()
            loss = causal_swce(logits, self.labels, self.weights)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logits.grad).all())
        for bad in (0, -1, math.nan, math.inf):
            weights = self.weights.clone(); weights[0, 2] = bad
            with self.assertRaises(ValueError):
                causal_swce(torch.randn(1, 6, 8), self.labels, weights)
        weights = self.weights.clone(); weights[0, 0] = 1
        with self.assertRaises(ValueError):
            causal_swce(torch.randn(1, 6, 8), self.labels, weights)

    def test_actual_trainer_branches_preserve_lora_gradients_and_accumulation(self):
        class TinyLoRALM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 6)
                self.embedding.weight.requires_grad_(False)
                self.register_buffer("base", torch.randn(6, 8))
                self.lora_A = torch.nn.Parameter(torch.randn(6, 2) * 0.1)
                self.lora_B = torch.nn.Parameter(torch.randn(2, 8) * 0.1)

            def forward(self, input_ids, attention_mask=None, labels=None, logits_to_keep=None):
                x = self.embedding(input_ids)
                logits = x @ self.base + 2 * (x @ self.lora_A @ self.lora_B)
                loss = None
                if labels is not None:
                    loss = torch.nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, 8), labels[:, 1:].reshape(-1), ignore_index=-100)
                if logits_to_keep is not None:
                    logits = logits[:, -logits_to_keep:, :]
                return SimpleNamespace(logits=logits, loss=loss)

        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        block = next(node for node in ast.walk(main) if isinstance(node, ast.With)
                     and any(isinstance(item.context_expr, ast.Name) and item.context_expr.id == "sync_ctx" for item in node.items))
        code = compile(ast.Module(body=[block], type_ignores=[]), "actual trainer loss", "exec")
        model = TinyLoRALM()
        results = {}
        for swce in (False, True):
            for optimized in (False, True):
                model.zero_grad(set_to_none=True)
                namespace = dict(model=model, torch=torch, seq=torch.tensor([[1, 2, 4, 5, 2, 0]]), lab=self.labels,
                                 attention=torch.ones_like(self.labels), semantic_tensor=self.weights if swce else None,
                                 sync_ctx=contextlib.nullcontext(), dtype=torch.float32, use_target_only=optimized,
                                 keep_by_example=[5], batch_indices=[0], batch_size=1, MICROBATCH=1, idx=0, GRAD_ACCUM=8, causal_swce=causal_swce,
                                 scaler=SimpleNamespace(scale=lambda loss: loss))
                with patch.object(torch, "autocast", return_value=contextlib.nullcontext()):
                    exec(code, namespace)
                torch.testing.assert_close(namespace["loss"], namespace["raw_loss"] / 8)
                self.assertIsNone(model.embedding.weight.grad)
                self.assertGreater(float(model.lora_A.grad.norm()), 0)
                self.assertGreater(float(model.lora_B.grad.norm()), 0)
                results[swce, optimized] = (namespace["raw_loss"].detach(), model.lora_A.grad.clone(), model.lora_B.grad.clone())
            for full, tail in zip(results[swce, False], results[swce, True]):
                torch.testing.assert_close(full, tail)


    def test_microbatch_padding_preserves_per_example_loss_and_gradients(self):
        encoded = [([1, 2, 3, 4, 0], [-100, -100, 3, 4, 0]),
                   ([2, 1, 0], [-100, 1, 0])]
        weights = [[0, 0, 2, 1.5, 1], [0, 2, 1]]
        seq, labels, attention, semantic = collate_sft_batch(encoded, weights, [0, 1], 7, device="cpu")
        self.assertEqual(seq.tolist()[1], [7, 7, 2, 1, 0])
        self.assertEqual(attention.tolist()[1], [0, 0, 1, 1, 1])
        self.assertEqual(labels.tolist()[1][:3], [-100, -100, -100])
        self.assertEqual(semantic.tolist()[1][:3], [0, 0, 0])
        torch.manual_seed(17)
        logits = torch.randn(2, 5, 8, requires_grad=True)
        separate = torch.stack([
            causal_swce(logits[i:i+1, -len(encoded[i][0]):],
                        torch.tensor([encoded[i][1]]), torch.tensor([weights[i]]))
            for i in range(2)
        ]).mean()
        reference_grad, = torch.autograd.grad(separate, logits)
        for keep in (None, 4):
            loss = causal_swce(logits if keep is None else logits[:, -keep:],
                               labels, semantic, logits_to_keep=keep)
            grad, = torch.autograd.grad(loss, logits)
            torch.testing.assert_close(loss, separate)
            torch.testing.assert_close(grad, reference_grad)
        self.assertIsNone(collate_sft_batch(encoded, [None, None], [0, 1], 7, device="cpu")[3])
        with self.assertRaises(ValueError):
            collate_sft_batch(encoded, [weights[0], None], [0, 1], 7, device="cpu")

    def test_actual_optimizer_update_counts_overflow_and_advances_scheduler_only_on_success(self):
        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        update = next(n for n in ast.walk(main) if isinstance(n, ast.If)
                      and isinstance(n.test, ast.BoolOp) and "accum >= GRAD_ACCUM" in ast.unparse(n.test))
        end = next(i for i, n in enumerate(update.body) if isinstance(n, ast.AugAssign)
                   and isinstance(n.target, ast.Name) and n.target.id == "step")
        update = ast.If(test=update.test, body=update.body[:end + 1], orelse=[])
        ast.fix_missing_locations(update)
        code = compile(ast.Module(body=[update], type_ignores=[]), "actual AMP update", "exec")
        for enabled in (True, False):
            parameter = torch.nn.Parameter(torch.tensor(1.0))
            optimizer = torch.optim.SGD([parameter], lr=0.1)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 ** step)
            scaler = torch.amp.GradScaler("cpu", enabled=enabled, init_scale=8, growth_interval=1)
            namespace = dict(torch=torch, GRAD_ACCUM=1, MICROBATCH=1, params=[parameter],
                             optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                             step=0, successful_updates=0, skipped_updates=0)
            outcomes = (True, False, True) if enabled else (True, True, True)
            successes = 0
            for expected_success in outcomes:
                before = parameter.detach().clone()
                previous_lr = optimizer.param_groups[0]["lr"]
                previous_scale = scaler.get_scale()
                scaler.scale(parameter * 0.2).backward()
                if not expected_success:
                    parameter.grad.fill_(float("inf"))
                namespace.update(accum=1, accum_examples=1, micro=1, total_micro=1)
                exec(code, namespace)
                successes += int(expected_success)
                self.assertEqual(namespace["update_succeeded"], expected_success)
                self.assertEqual(namespace["successful_updates"], successes)
                self.assertEqual(scheduler.last_epoch, successes)
                self.assertIsNone(parameter.grad)
                if expected_success:
                    self.assertLess(float(parameter.detach()), float(before))
                    self.assertLess(optimizer.param_groups[0]["lr"], previous_lr)
                    self.assertGreaterEqual(scaler.get_scale(), previous_scale)
                else:
                    torch.testing.assert_close(parameter.detach(), before)
                    self.assertEqual(optimizer.param_groups[0]["lr"], previous_lr)
                    self.assertLess(scaler.get_scale(), previous_scale)
            self.assertEqual(namespace["step"], 3)
            self.assertEqual(namespace["skipped_updates"], 1 if enabled else 0)
            self.assertEqual(namespace["successful_updates"] + namespace["skipped_updates"], 3)

    def test_final_partial_accumulation_updates_step_245_and_syncs_ddp(self):
        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        sync = next(n for n in ast.walk(main) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "sync_ctx" for t in n.targets))
        update = next(n for n in ast.walk(main) if isinstance(n, ast.If)
                      and isinstance(n.test, ast.BoolOp) and "accum >= GRAD_ACCUM" in ast.unparse(n.test))
        # Execute the real update through step += 1; omit only logging/checkpoints.
        end = next(i for i, n in enumerate(update.body) if isinstance(n, ast.AugAssign)
                   and isinstance(n.target, ast.Name) and n.target.id == "step")
        update = ast.If(test=update.test, body=update.body[:end + 1], orelse=[])
        ast.fix_missing_locations(update)
        code = compile(ast.Module(body=[sync, update], type_ignores=[]), "trainer final accumulation", "exec")
        for sizes, microbatch, grad_accum in (([1] * 8, 1, 8), ([1] * 5, 1, 8),
                                               ([2] * 4, 2, 4), ([2, 2, 1], 2, 4)):
            count = sum(sizes)
            parameter = torch.nn.Parameter(torch.tensor(1.0))
            optimizer = torch.optim.SGD([parameter], lr=0.1)
            for i in range(count):
                (parameter * (i + 1) / (grad_accum * microbatch)).backward()
            captured = []
            scheduler_steps = []
            optimizer_step = optimizer.step
            def record_step(optimizer):
                captured.append(parameter.grad.clone())
                optimizer_step()
            namespace = dict(torch=torch, contextlib=contextlib, GRAD_ACCUM=grad_accum,
                             accum=len(sizes), accum_examples=count, MICROBATCH=microbatch,
                             micro=979, total_micro=979, world_size=2,
                             model=SimpleNamespace(no_sync=lambda: self.fail("final microstep must synchronize")),
                             params=[parameter], optimizer=optimizer, step=244, successful_updates=244, skipped_updates=0,
                             scaler=SimpleNamespace(unscale_=lambda optimizer: None, step=record_step, update=lambda: None, get_scale=lambda: 1.0),
                             scheduler=SimpleNamespace(step=lambda: scheduler_steps.append(1)))
            with patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=lambda params, norm: 0.0):
                exec(code, namespace)
            torch.testing.assert_close(captured[0], torch.tensor((count + 1) / 2))
            self.assertEqual(namespace["step"], 245)
            self.assertEqual(namespace["accum"], 0)
            self.assertEqual(scheduler_steps, [1])
            self.assertIsNone(parameter.grad)
            torch.testing.assert_close(parameter.detach(), torch.tensor(1 - 0.1 * (count + 1) / 2))


class CallerTypeScriptAndSplitTests(unittest.TestCase):
    def test_trainer_loss_configuration_accepts_ce_swce_only(self):
        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        index = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CALLER_LOSS")
        code = compile(ast.Module(body=tree.body[index:index+2], type_ignores=[]), "loss configuration", "exec")
        for setting, expected in ((None, "swce"), ("ce", "ce"), ("SWCE", "swce")):
            with patch.dict(os.environ, {} if setting is None else {"LIFEMATE_CALLER_LOSS": setting}, clear=True):
                namespace = {"os": os}
                exec(code, namespace)
                self.assertEqual(namespace["CALLER_LOSS"], expected)
        with patch.dict(os.environ, {"LIFEMATE_CALLER_LOSS": "other"}, clear=True):
            with self.assertRaises(ValueError): exec(code, {"os": os})

    def setUp(self):
        self.catalog = Catalog.from_dict({"apps": [{"id": "sms", "name_vi": "SMS", "tools": [{
            "name": "sms.send", "kind": "write", "parameters": {"properties": {
                "contact_id": {"type": "string", "x-ref": "contacts.contacts"},
                "phone_number": {"type": "string"}, "content": {"type": "string", "x-match": "fuzzy"},
                "channel": {"type": "string", "enum": ["sms", "ott"]},
                "metadata": {"type": "object", "properties": {
                    "priority": {"type": "integer", "minimum": 0},
                    "tags": {"type": "array", "items": {"type": "string", "enum": ["work", "home"]}},
                }, "required": ["priority"]},
            }, "required": ["content"], "x-one-of": [["contact_id"], ["phone_number"]]},
        }]}, {"id": "sys", "tools": [{"name": "sys.ask_missing_info", "kind": "meta", "parameters": {
            "properties": {"tool_name": {"type": "string"}, "params": {"type": "array", "items": {"type": "string"}}},
            "required": ["tool_name", "params"],
        }}]}]})

    def test_call_ask_finish_use_the_actual_runtime_ts_renderer(self):
        for calls in ([{"name": "sms.send", "arguments": {"phone_number": "0901234567", "content": "Xin chào"}}],
                      [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["content"]}}], []):
            sample = Sample({"id": "real_sft", "audio_text": "Nhắn tin giúp tôi", "context": {
                "installed_apps": {"sms": {"tools": ["sms.send"]}},
            }, "label": {"tool_calls": calls, "tool_results": [{"ok": True}]}}, "train")
            with patch.object(prompts, "render_tool_schema_ts", wraps=render_tool_schema_ts) as renderer, \
                    patch.object(prompts, "compact_tool_line_ts", wraps=compact_tool_line_ts), \
                    patch.object(prompts, "render_tool_schema", side_effect=AssertionError("legacy DSL")), \
                    patch.object(prompts, "compact_tool_line", side_effect=AssertionError("legacy DSL")):
                examples = build_examples(self.catalog, [sample], tasks=("caller",), top_k=4)
                self.assertGreater(renderer.call_count, 0)
                for example in examples:
                    prompt = example.messages[1]["content"]
                    expected = (render_tool_schema_ts(self.catalog.tools["sms.send"]) if sample.gold_apps else
                                compact_tool_line_ts(self.catalog.tools["sms.send"], include_description=False, required_only=True))
                    self.assertIn(expected, prompt)
                    self.assertIn("declare const tools: {", prompt)
                    if sample.gold_apps:
                        self.assertIn("content: string; // fuzzy", prompt)
                        self.assertIn("contact_id?: string; // ref contacts.contacts", prompt)
                        self.assertIn('channel?: "sms" | "ott";', prompt)
                        self.assertIn("priority: number; // min 0", prompt)
                        self.assertIn('tags?: ("work" | "home")[];', prompt)
                    trace = [] if example.step == 0 else [ToolRecord(
                        tool=calls[0]["name"], arguments=calls[0]["arguments"], result={"ok": True}, step=1)]
                    self.assertEqual(example.messages, prompts.caller_messages(
                        prepare_sample(sample), self.catalog, sample.gold_apps[:4], trace,
                        step=example.step, max_steps=10,
                    ))
                    backend = ScriptedBackend([example.target])
                    Caller(backend, self.catalog, max_steps=10).next_action(
                        prepare_sample(sample), sample.gold_apps[:4], trace, step=example.step,
                    )
                    self.assertEqual(backend.calls[0], example.messages)
                    tokenizer = CharacterTokenizer(); ids = tokenizer.encode(example.target) + [0]
                    weights = build_loss_weights(example.target, ids, tokenizer, len(tokenizer.encode(prompt)))
                    self.assertTrue(all(w == 0 for w in weights[:len(tokenizer.encode(prompt))]))
                actions = [json.loads(example.target)["action"] for example in examples]
                self.assertEqual(actions, ["finish"] if not calls else ["ask"] if calls[0]["name"] == "sys.ask_missing_info" else ["call", "finish"])

    def test_ts_render_failure_is_not_replaced_by_legacy_format(self):
        sample = Sample({"id": "ts_failure", "audio_text": "Nhắn tin", "context": {
            "installed_apps": {"sms": {"tools": ["sms.send"]}},
        }, "label": {"tool_calls": [{"name": "sms.send", "arguments": {"content": "Xin chào"}}]}}, "train")
        with patch.object(prompts, "render_tool_schema_ts", side_effect=RuntimeError("TS renderer failed")), \
                patch.object(prompts, "render_tool_schema", side_effect=AssertionError("legacy DSL fallback")):
            with self.assertRaisesRegex(RuntimeError, "TS renderer failed"):
                build_examples(self.catalog, [sample], tasks=("caller",))

    def test_exact_200_ids_holdout_order_and_no_leakage(self):
        samples = [Sample({"id": str(i)}, "train") for i in range(205)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.txt"
            path.write_text("\n".join(str(i) for i in reversed(range(200))))
            train, val = split_caller_samples(samples, path)
            self.assertEqual([s.id for s in val], [str(i) for i in reversed(range(200))])
            self.assertEqual([s.id for s in train], [str(i) for i in range(200, 205)])
            for ids in ([str(i) for i in range(199)], [str(i) for i in range(199)] + ["0"],
                        [str(i) for i in range(199)] + ["unknown"]):
                path.write_text("\n".join(ids))
                with self.assertRaises(ValueError): split_caller_samples(samples, path)

    def test_trainer_uses_explicit_split_without_falling_back_and_preserves_planner_split(self):
        tree = ast.parse((PROJECT / "scripts/lifemate_sft.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        start = next(i for i, node in enumerate(main.body) if isinstance(node, ast.AnnAssign)
                     and isinstance(node.target, ast.Name) and node.target.id == "val_ids")
        end = next(i for i, node in enumerate(main.body) if isinstance(node, ast.AnnAssign)
                   and isinstance(node.target, ast.Name) and node.target.id == "sft_stats")
        code = compile(ast.Module(body=main.body[start:end], type_ignores=[]), "trainer split", "exec")
        eval_assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                               and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "EVAL_N")
        eval_code = compile(ast.Module(body=[eval_assignment], type_ignores=[]), "eval size", "exec")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids_file = root / "split.txt"
            ids_file.write_text("\n".join(str(i) for i in range(200)))
            (root / "validation_100_ids.txt").write_text("\n".join(str(i) for i in range(100)))
            samples = [Sample({"id": str(i)}, "train") for i in range(205)]

            def namespace(task):
                return dict(Path=Path, os=os, SRC=root, WORK=root, root=root, samples=samples,
                            TASKS=(task,), REPORT={}, read_ids=read_ids, stratified_dev_ids=stratified_dev_ids,
                            split_caller_samples=split_caller_samples, __file__=str(PROJECT / "scripts/lifemate_sft.py"))

            with patch.dict(os.environ, {"LIFEMATE_VALIDATION_IDS_FILE": str(ids_file)}, clear=True):
                caller = namespace("caller")
                exec(code, caller); exec(eval_code, caller)
                self.assertEqual(len(caller["train_samples"]), 5)
                self.assertEqual(len(caller["dev_samples"]), 200)
                self.assertEqual(caller["EVAL_N"], 200)
                self.assertEqual(caller["val_source"], str(ids_file))
                planner = namespace("planner")
                exec(code, planner); exec(eval_code, planner)
                self.assertEqual(len(planner["train_samples"]), 105)
                self.assertEqual(len(planner["dev_samples"]), 100)
                self.assertEqual(planner["EVAL_N"], 100)
                ids_file.write_text("")
                with patch.object(os, "walk", side_effect=AssertionError("unexpected alternative split search")):
                    with self.assertRaises(ValueError): exec(code, namespace("caller"))
                ids_file.unlink()
                with self.assertRaises(FileNotFoundError): exec(code, namespace("caller"))


if __name__ == "__main__":
    unittest.main()
