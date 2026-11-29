"""Release checks for reviewed planner labels, TypeScript prompts and dataset parity."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from lifemate.data import load_samples
from lifemate.planner_data import apply_planner_overrides
from lifemate.train_planner import prepare_data, parser, training_options


ROOT = Path(__file__).resolve().parents[2]


class PlannerCoverageTests(unittest.TestCase):
    def test_reviewed_labels_keep_caller_traces_and_split_isolation(self):
        raw = load_samples(ROOT / "train+public_test", "train")
        updated, ids = apply_planner_overrides(raw)
        self.assertEqual(len(ids), 74)
        for original, corrected in zip(raw, updated):
            self.assertEqual(original.gold_calls, corrected.gold_calls)
            self.assertEqual(original.gold_apps, corrected.gold_apps)
            self.assertEqual(original.label.get("final_state"), corrected.label.get("final_state"))
        examples, audit = prepare_data(ROOT / "train+public_test", ROOT / "split.txt", 5)
        self.assertEqual([len(examples[name]) for name in ("train", "validation")], [1345, 200])
        self.assertEqual(len(audit["corrected_train_ids"]), 68)
        self.assertEqual(len(audit["corrected_validation_ids"]), 6)
        self.assertFalse(set(audit["splits"]["train"]["ids"]) & set(audit["splits"]["validation"]["ids"]))
        by_id = {example.sample_id: example for group in examples.values() for example in group}
        self.assertEqual(json.loads(by_id["train_0013"].target)["apps"], ["weather", "calendar", "contacts", "sms"])
        self.assertIn("calendar", json.loads(by_id["train_0482"].target)["apps"])
        self.assertIn("smart_home", json.loads(by_id["train_0774"].target)["apps"])
        self.assertIn("smart_home", json.loads(by_id["train_1056"].target)["apps"])
        self.assertEqual(json.loads(by_id["train_0082"].target)["apps"], [])
        self.assertEqual(json.loads(by_id["train_0122"].target)["apps"], ["reminders"])
        for example in by_id.values():
            self.assertIn("type InstalledAppId", example.messages[1]["content"])
            self.assertIn("type PlannerOutput", example.messages[1]["content"])
            self.assertEqual(set(json.loads(example.target)), {"apps"})

    def test_top_four_fails_instead_of_silently_dropping_required_apps(self):
        with self.assertRaisesRegex(ValueError, "truncate planner"):
            prepare_data(ROOT / "train+public_test", ROOT / "split.txt", 4)

    def test_unknown_app_and_stale_gold_override_are_rejected(self):
        samples = load_samples(ROOT / "train+public_test", "train")
        sample = samples[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overrides.json"
            for record in (
                {"gold_apps": sample.gold_apps, "planner_apps": ["invented"]},
                {"gold_apps": [], "planner_apps": sample.gold_apps},
            ):
                path.write_text(json.dumps({"overrides": {sample.id: record}}))
                with self.assertRaises(ValueError):
                    apply_planner_overrides(samples, path)

    def test_reference_training_hyperparameters_are_preserved(self):
        args = parser().parse_args(["--output", "/tmp/planner-test"])
        self.assertEqual((args.top_k, args.max_length, args.rank, args.seed), (5, 2048, 16, 13))
        self.assertEqual((args.batch_size, args.eval_batch_size, args.gradient_accumulation), (2, 2, 4))
        self.assertEqual((args.epochs, args.learning_rate), (2, 5e-5))
        options = training_options(args, False, True)
        self.assertEqual((options["optim"], options["warmup_steps"], options["save_steps"]), ("adamw_8bit", 10, 100))
        self.assertFalse(options["fp16"])
        self.assertFalse(options["bf16"])

    def test_packaged_labels_match_the_trainer_and_hashes(self):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_planner_unsloth_dataset import build_dataset
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = build_dataset(ROOT / "train+public_test", output, ROOT / "split.txt")
            with zipfile.ZipFile(output / "planner_bundle.zip") as archive:
                for name, digest in manifest["files_sha256"].items():
                    self.assertEqual(hashlib.sha256(archive.read("Pipeline/" + name)).hexdigest(), digest)
                archive.extractall(output)
            root = output / "Pipeline/data"
            examples, audit = prepare_data(root, ROOT / "split.txt", 5)
            self.assertEqual(manifest["counts"], {"train": 1345, "validation": 200})
            self.assertEqual(len(audit["corrected_train_ids"]), 68)
            for name, rows in examples.items():
                bundled = [json.loads(line) for line in (output / f"Pipeline/planner_{name}.jsonl").read_text().splitlines()]
                self.assertEqual(bundled, [row.as_row() for row in rows])


if __name__ == "__main__":
    unittest.main()
