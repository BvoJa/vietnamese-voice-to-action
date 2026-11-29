"""Merge both inference groups and verify all 634 LifeMate submission records."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from lifemate.data import load_samples
from predict_public_test import validate_submission, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group0", type=Path, required=True)
    parser.add_argument("--group1", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("train+public_test"))
    parser.add_argument("--out", type=Path, default=Path("reports/public_test_full_pipeline/final"))
    args = parser.parse_args()
    ids = [s.id for s in load_samples(args.root, "public_test")]
    assert len(ids) == len(set(ids)) == 634
    merged, reports = {}, []
    for group, directory in enumerate((args.group0, args.group1)):
        report = json.loads((directory / "run_manifest.json").read_text())
        assert report["group"] == group and report["errors"] == 0 and report["replay_verified"]
        rows = list(map(json.loads, (directory / f"submission_group{group}.jsonl").read_text().splitlines()))
        expected = [sid for i, sid in enumerate(ids) if i % 4 in (group * 2, group * 2 + 1)]
        assert [r["id"] for r in rows] == expected
        for row in rows:
            assert row["id"] not in merged
            merged[row["id"]] = row
        reports.append(report)
    assert reports[0]["input_manifest_sha256"] == reports[1]["input_manifest_sha256"]
    assert set(merged) == set(ids)
    rows = [merged[sid] for sid in ids]
    validate_submission(rows, ids, args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "submission.jsonl"
    write_jsonl(output, rows)
    with zipfile.ZipFile(args.out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, "submission.jsonl")
    summary = {"samples": 634, "shards": [159, 159, 158, 158], "complete_ids": True,
               "record_fields": ["id", "tool_calls", "state_hash"], "state_replay_verified": 634,
               "total_calls": sum(len(r["tool_calls"]) for r in rows),
               "empty_predictions": sum(not r["tool_calls"] for r in rows),
               "submission_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "groups": reports}
    (args.out / "submission_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
