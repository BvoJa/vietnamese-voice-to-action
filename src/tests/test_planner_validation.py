import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from lifemate.planner_validation import score_prediction, aggregate, validate_planner, merge_validation_shards


def prediction(raw, gold, installed=("calendar", "sms", "contacts"), **extra):
    return score_prediction(raw, gold, installed, top_k=5, **extra)


class PlannerValidationTests(unittest.TestCase):
    def test_distributed_validation_merges_every_id_in_split_order(self):
        examples = [SimpleNamespace(sample_id=str(i)) for i in range(200)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for rank in range(2):
                folder = output / f"validation_rank{rank}"
                folder.mkdir()
                rows = [dict(prediction('{"apps":["sms"]}', ["sms"]), id=ex.sample_id,
                             seconds=0.1, input_tokens=5, output_tokens=4, has_history=False)
                        for ex in examples[rank::2]]
                (folder / "planner_validation_predictions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows))
            metrics = merge_validation_shards(examples, output, 2, 5, {"world_size": 2})
            self.assertEqual(metrics["n"], 200)
            self.assertEqual(metrics["exact_app_set_accuracy"], 1)
            rows = [json.loads(line) for line in (output / "planner_validation_predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], [str(i) for i in range(200)])
            shard = output / "validation_rank1/planner_validation_predictions.jsonl"
            shard.write_text(shard.read_text() + shard.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "missing, duplicate or misplaced"):
                merge_validation_shards(examples, output, 2, 5, {})

    def test_order_is_ignored_but_extra_apps_lower_precision(self):
        exact = prediction('{"apps":["sms","calendar"]}', ["calendar", "sms"])
        self.assertTrue(exact["exact"])
        extra = prediction('{"apps":["calendar","sms"]}', ["calendar"])
        report = aggregate([dict(extra, seconds=1, input_tokens=100, output_tokens=10, has_history=False)])
        self.assertEqual(report["full_app_coverage"], 1)
        self.assertEqual(report["app_recall_micro"], 1)
        self.assertEqual(report["app_precision_micro"], 0.5)
        self.assertEqual(report["exact_app_set_accuracy"], 0)

    def test_invalid_output_cannot_get_credit_for_empty_gold(self):
        for raw in ("not JSON", '{"apps":null}', '{"apps":"calendar"}', '```json\n{"apps":[]}\n```'):
            row = prediction(raw, [])
            self.assertFalse(row["json_valid"])
            self.assertFalse(row["exact"])
        self.assertTrue(prediction('{"apps":[]}', [])["exact"])

    def test_unknown_apps_duplicates_over_limit_and_truncation_are_visible(self):
        row = prediction('{"apps":["calendar","invented"]}', ["calendar"])
        self.assertEqual(row["uninstalled_apps"], ["invented"])
        self.assertFalse(row["exact"])
        self.assertTrue(row["full_coverage"])
        row = prediction('{"apps":["calendar","calendar"]}', ["calendar"])
        self.assertEqual(row["duplicate_apps"], ["calendar"])
        self.assertFalse(row["exact"])
        self.assertTrue(score_prediction('{"apps":["calendar","sms"]}', [], ["calendar", "sms"], top_k=1)["over_top_k"])
        self.assertFalse(prediction('{"apps":[]}', [], truncated=True)["exact"])

    def test_micro_metrics_empty_cases_and_groups(self):
        cases = [("a", '{"apps":["sms"]}', ["sms"], True),
                 ("b", '{"apps":[]}', ["calendar"], False),
                 ("c", '{"apps":[]}', [], False),
                 ("d", 'broken', [], True)]
        rows = [dict(prediction(raw, gold), id=sid, has_history=history,
                     seconds=i + 1, input_tokens=100, output_tokens=10)
                for i, (sid, raw, gold, history) in enumerate(cases)]
        report = aggregate(rows)
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["exact_app_set_accuracy"], 0.5)
        self.assertEqual(report["app_precision_micro"], 1)
        self.assertEqual(report["app_recall_micro"], 0.5)
        self.assertAlmostEqual(report["app_f1_micro"], 2 / 3)
        self.assertEqual(report["empty_request_accuracy"], 0.5)
        self.assertEqual(report["false_empty_rate"], 0.5)
        self.assertEqual(report["latency_seconds"]["p95"], 4)
        self.assertEqual(report["by_gold_app_count"]["0"]["n"], 2)
        self.assertEqual(report["by_history"]["with_history"]["n"], 2)
        self.assertEqual(report["per_app"]["calendar"]["support"], 1)

    def test_validation_generates_without_targets_and_writes_every_id(self):
        messages = [{"role": "user", "content": "request only"}]
        examples = [SimpleNamespace(sample_id="a", messages=messages, target='{"apps":["sms"]}'),
                    SimpleNamespace(sample_id="b", messages=messages, target='{"apps":[]}')]
        samples = {sid: SimpleNamespace(installed_apps={"sms": {}}, history=[]) for sid in ("a", "b")}
        seen = []

        def generate(prompt):
            seen.append(prompt)
            self.assertIs(prompt, messages)
            return {"raw_text": '{"apps":[]}', "seconds": 0.1, "input_tokens": 5,
                    "output_tokens": 4, "truncated": False}

        with tempfile.TemporaryDirectory() as tmp:
            report = validate_planner(examples, samples, generate, Path(tmp), top_k=5,
                                      metadata={"checkpoint": "best"})
            self.assertEqual(len(seen), 2)
            self.assertEqual(report["n"], 2)
            self.assertEqual(report["checkpoint"], "best")
            rows = [json.loads(line) for line in (Path(tmp) / "planner_validation_predictions.jsonl").read_text().splitlines()]
            self.assertEqual([row["id"] for row in rows], ["a", "b"])
            self.assertEqual(json.loads((Path(tmp) / "planner_validation_metrics.json").read_text())["n"], 2)


if __name__ == "__main__":
    unittest.main()
