"""Planner-only val200: predict app focus, compare gold sets, never run Caller/tools."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples, prepare_sample, read_ids
from lifemate.planner import Planner


def compare_apps(predicted, gold):
    p, g = set(predicted), set(gold)
    hits = len(p & g)
    return {"predicted_apps": list(predicted), "gold_apps": list(gold),
            "missing_apps": sorted(g - p), "extra_apps": sorted(p - g),
            "correct_apps": sorted(p & g), "exact": p == g, "gold_covered": g <= p,
            "precision": hits / len(p) if p else float(not g),
            "recall": hits / len(g) if g else 1.0,
            "f1": 2 * hits / (len(p) + len(g)) if p or g else 1.0,
            "gold_count_exceeds_top_k": len(g) > 4}


def evaluate_one(planner, sample):
    started = time.monotonic()
    decision = planner.plan(prepare_sample(sample))
    return {"id": sample.id, **compare_apps(decision.apps, sample.gold_apps),
            "parsed": decision.parsed, "fallback": decision.fallback, "error": decision.error,
            "raw_output": decision.raw_text, "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    args = parser.parse_args()
    ids = read_ids(args.ids_file)
    assert len(ids) == len(set(ids)) == 200
    all_samples = {s.id: s for s in load_samples(args.root, "train")}
    samples = [all_samples[sid] for sid in ids]
    catalog = Catalog.load(catalog_path(args.root, "train"))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        from lifemate.llm import TransformersBackend
        backend = TransformersBackend(args.model, device="cuda:0", dtype="float16",
                                      max_input_tokens=8192, attn_implementation="sdpa",
                                      load_in_4bit=True, local_files_only=True)
        planner = Planner(backend, catalog, top_k=4, max_new_tokens=96, max_history_chars=3200, seed=13)
        rows = []
        for i, sample in enumerate(samples[args.worker::2], 1):
            row = evaluate_one(planner, sample)
            rows.append(row)
            print(json.dumps({"rank": args.worker, "progress": f"{i}/100", **row}, ensure_ascii=False), flush=True)
        assert len(rows) == 100
        (args.out / f"rank{args.worker}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return
    started = time.monotonic()
    processes = []
    for rank in range(2):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(rank), TOKENIZERS_PARALLELISM="false",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
        command = [sys.executable, str(Path(__file__).resolve()), "--root", str(args.root),
                   "--ids-file", str(args.ids_file), "--model", args.model, "--out", str(args.out), "--worker", str(rank)]
        processes.append(subprocess.Popen(command, env=env))
    assert [p.wait() for p in processes] == [0, 0]
    by_id = {}
    for rank in range(2):
        rows = [json.loads(l) for l in (args.out / f"rank{rank}.jsonl").read_text().splitlines()]
        assert len(rows) == 100
        for row in rows:
            assert row['id'] not in by_id
            by_id[row['id']] = row
    assert set(by_id) == set(ids)
    rows = [by_id[sid] for sid in ids]
    tp = sum(len(r['correct_apps']) for r in rows)
    predicted = sum(len(r['predicted_apps']) for r in rows)
    gold = sum(len(r['gold_apps']) for r in rows)
    groups = Counter("exact" if r['exact'] else "missing_and_extra" if r['missing_apps'] and r['extra_apps']
                     else "missing_only" if r['missing_apps'] else "extra_only" for r in rows)
    summary = {"n": 200, "mode": "planner_only", "shards": [100, 100], "adapter": None,
               "top_k": 4, "max_new_tokens": 96, "max_history_chars": 3200, "seed": 13,
               "dtype": "float16", "load_in_4bit": True, "max_input_tokens": 8192,
               "exact_app_sets": sum(r['exact'] for r in rows),
               "exact_app_set_accuracy": sum(r['exact'] for r in rows)/200,
               "gold_covered_samples": sum(r['gold_covered'] for r in rows),
               "nonempty_gold_samples": sum(bool(r['gold_apps']) for r in rows),
               "nonempty_gold_covered": sum(r['gold_covered'] and bool(r['gold_apps']) for r in rows),
               "micro_precision": tp/predicted if predicted else 0,
               "micro_recall": tp/gold if gold else 1,
               "micro_f1": 2*tp/(predicted+gold) if predicted+gold else 1,
               "macro_precision": sum(r['precision'] for r in rows)/200,
               "macro_recall": sum(r['recall'] for r in rows)/200,
               "macro_f1": sum(r['f1'] for r in rows)/200,
               "parsed": sum(r['parsed'] for r in rows), "fallbacks": sum(r['fallback'] for r in rows),
               "errors": sum(bool(r['error']) for r in rows), "groups": dict(groups),
               "gold_count_exceeds_top_k": [r['id'] for r in rows if r['gold_count_exceeds_top_k']],
               "wall_seconds": time.monotonic()-started}
    (args.out / 'planner_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    (args.out / 'planner_results.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    with (args.out / 'planner_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k,v in r.items()})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
