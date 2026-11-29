"""CPU checks for planner split isolation, loss masking and training configuration."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lifemate.llm import TransformersBackend
from lifemate.prompts import render_nonthinking_prompt
from lifemate.train_planner import encode_data, parser, prepare_data, training_options, lora_target_modules, model_precision
from lifemate.planner_training import encode_example


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        self.thinking = kwargs["enable_thinking"]
        return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text, **kwargs):
        return [1, 2, 3]

    def __call__(self, text, **kwargs):
        return {"input_ids": [4, 5]}


class PlannerTrainingTests(unittest.TestCase):
    def test_lora_targets_are_leaf_names_and_exclude_vision(self):
        class Linear:
            pass

        model = SimpleNamespace(named_modules=lambda: iter([
            ("model.language_model.layers.0.linear_attn.in_proj_qkv", Linear()),
            ("model.language_model.layers.0.linear_attn.out_proj", Linear()),
            ("model.language_model.layers.1.self_attn.q_proj", Linear()),
            ("model.language_model.layers.1.mlp.down_proj", Linear()),
            ("model.visual.layers.0.attn.k_proj", Linear()),
        ]))
        with patch.dict("sys.modules", {"torch": SimpleNamespace(nn=SimpleNamespace(Linear=Linear))}):
            targets = lora_target_modules(model)
        self.assertEqual(targets, ["down_proj", "in_proj_qkv", "out_proj", "q_proj"])
        self.assertTrue(all("." not in name for name in targets))

    def test_forced_float32_disables_trainer_autocast_and_records_weight_dtypes(self):
        weights = [SimpleNamespace(dtype="torch.float16", numel=lambda: 10),
                   SimpleNamespace(dtype="torch.float32", numel=lambda: 2)]
        model = SimpleNamespace(_unsloth_forced_float32=True, parameters=lambda: iter(weights))
        precision = model_precision(model, bf16=False)
        self.assertTrue(precision["unsloth_forced_float32"])
        self.assertEqual(precision["parameter_elements_by_dtype"], {"torch.float16": 10, "torch.float32": 2})
        args = parser().parse_args(["--output", "/tmp/planner"])
        for bf16 in (False, True):
            options = training_options(args, bf16, force_float32=True)
            self.assertFalse(options["fp16"])
            self.assertFalse(options["bf16"])
        self.assertTrue(training_options(args, True)["bf16"])
        self.assertFalse(training_options(args, True)["fp16"])
        self.assertTrue(training_options(args, False)["fp16"])

    def test_release_split_has_200_disjoint_validation_samples(self):
        pipeline = Path(__file__).resolve().parents[2]
        root = pipeline / "train+public_test"
        if not (root / "train/train.jsonl").is_file():
            self.skipTest("Competition data is not available")
        examples, audit = prepare_data(root, pipeline / "split.txt", 5)
        self.assertEqual(len(examples["train"]), 1345)
        self.assertEqual(len(examples["validation"]), 200)
        self.assertFalse(set(audit["splits"]["train"]["ids"]) & set(audit["splits"]["validation"]["ids"]))
        targets = [json.loads(row.target)["apps"] for row in examples["validation"]]
        self.assertIn([], targets)
        self.assertTrue(any(len(apps) == 5 for apps in targets))

    def test_training_and_inference_share_disabled_thinking_prefix(self):
        tok = Tokenizer()
        ex = SimpleNamespace(messages=[{"role": "user", "content": "hi"}], target='{"apps":[]}')
        row = encode_example(tok, ex, 20)
        self.assertFalse(tok.thinking)
        backend = TransformersBackend.__new__(TransformersBackend)
        backend.tokenizer = tok
        backend._thinking_kwarg = None
        self.assertEqual(backend._render(ex.messages), render_nonthinking_prompt(tok, ex.messages))
        self.assertFalse(tok.thinking)
        self.assertEqual(row["labels"], [-100, -100, -100, 4, 5, 99])
        self.assertEqual(row["input_ids"], [1, 2, 3, 4, 5, 99])

    def test_ignored_disable_thinking_flag_is_rejected(self):
        tok = Tokenizer()
        tok.apply_chat_template = lambda *a, **kw: "<|im_start|>assistant\n<think>\n"
        with self.assertRaisesRegex(ValueError, "unclosed thinking"):
            render_nonthinking_prompt(tok, [])

    def test_overlength_validation_is_not_silently_discarded(self):
        ex = SimpleNamespace(sample_id="held_out", messages=[], target='{"apps":[]}')
        with self.assertRaisesRegex(ValueError, "held_out"):
            encode_data(Tokenizer(), {"train": [ex], "validation": [ex]}, 5)

    def test_checkpoint_selection_and_smoke_schedule(self):
        args = parser().parse_args(["--output", "/tmp/planner"])
        options = training_options(args, False)
        self.assertEqual(options["eval_steps"], 100)
        self.assertEqual(options["save_steps"], 100)
        self.assertTrue(options["load_best_model_at_end"])
        self.assertEqual(options["metric_for_best_model"], "eval_loss")
        self.assertFalse(options["greater_is_better"])
        args.smoke = True
        options = training_options(args, False)
        self.assertEqual(options["max_steps"], 4)
        self.assertEqual(options["eval_steps"], options["save_steps"])
        self.assertLess(options["save_steps"], options["max_steps"])

    def test_fixed_split_is_validated_before_building_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp) / "split.txt"
            split.write_text("train_0001\n" * 200)
            with self.assertRaisesRegex(ValueError, "200 unique"):
                prepare_data(Path(tmp), split, 5)
            split.write_text("\n".join(f"unknown_{i}" for i in range(200)))
            (Path(tmp) / "train").mkdir()
            (Path(tmp) / "train/train.jsonl").write_text(json.dumps({"id": "train_0001"}) + "\n")
            with self.assertRaisesRegex(ValueError, "Unknown validation IDs"):
                prepare_data(Path(tmp), split, 5)


if __name__ == "__main__":
    unittest.main()
