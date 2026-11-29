"""Evaluate the saved Caller adapter on fixed val200 with all gold apps, two GPUs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lifemate.caller import Caller
from lifemate.catalog import Catalog
from lifemate.data import Sample, catalog_path, load_samples, read_ids
from lifemate.planner import GoldPlanner, Planner
from lifemate.llm import AdapterView
from lifemate.runtime import AgentConfig, LifeMateAgent, make_tool_env
from lifemate.scoring import evaluate_predictions


def with_asr_text(sample, bucket):
    current = bucket.get("current")
    history_text = bucket.get("history")
    if not isinstance(current, str) or not current.strip() or not isinstance(history_text, list):
        raise ValueError(f"Incomplete ASR mapping for {sample.id}")
    history, turn = [], 0
    for message in sample.history:
        item = dict(message)
        if item.get("role") == "user":
            if turn >= len(history_text) or not isinstance(history_text[turn], str) or not history_text[turn].strip():
                raise ValueError(f"Missing ASR history turn {sample.id}:{turn}")
            item["text"] = item["audio_text"] = history_text[turn]
            turn += 1
        history.append(item)
    if turn != len(history_text):
        raise ValueError(f"ASR history count mismatch for {sample.id}")
    return Sample(raw={**sample.raw, "audio_text": current, "history": history}, split=sample.split, root=sample.root)


def make_agent(backend, catalog, top_k, planner_mode="gold"):
    planner = (GoldPlanner(catalog, top_k=top_k) if planner_mode == "gold" else
               Planner(AdapterView(backend, enabled=False), catalog, top_k=top_k,
                       max_new_tokens=96, max_history_chars=3200, seed=13))
    return LifeMateAgent(catalog, planner,
                        Caller(backend, catalog, max_new_tokens=160, max_history_chars=10000,
                               max_steps=10, seed=13, schema_style="ts"),
                        config=AgentConfig(top_k=top_k, max_steps=10, max_reprompts=2,
                                           auto_read=True, auto_ask=True, max_history_chars=10000,
                                           planner_max_history_chars=3200))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Pinned local base-model snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--planner", choices=("gold", "model"), default="gold")
    parser.add_argument("--transcripts", type=Path)
    args = parser.parse_args()
    ids = read_ids(args.ids_file)
    assert len(ids) == len(set(ids)) == 200
    samples_by_id = {s.id: s for s in load_samples(args.root, "train")}
    samples = [samples_by_id[sid] for sid in ids]
    if args.transcripts:
        mapping = json.loads(args.transcripts.read_text())
        assert set(mapping) == set(ids), "ASR mapping must contain exactly val200"
        samples = [with_asr_text(sample, mapping[sample.id]) for sample in samples]
    top_k = 4 if args.planner == "model" else max(1, max(len(s.gold_apps) for s in samples))
    catalog = Catalog.load(catalog_path(args.root, "train"))
    args.out.mkdir(parents=True, exist_ok=True)
    assert (args.adapter / "adapter_config.json").is_file()
    assert (args.adapter / "adapter_model.safetensors").is_file()
    if args.worker is not None:
        from lifemate.llm import TransformersBackend
        backend = TransformersBackend(args.model, device="cuda:0", dtype="float16",
                                      max_input_tokens=8192, attn_implementation="sdpa",
                                      load_in_4bit=True, adapter_path=str(args.adapter), local_files_only=True)
        agent = make_agent(backend, catalog, top_k, args.planner)
        shard = samples[args.worker::2]
        assert len(shard) == 100
        runs = []
        for i, sample in enumerate(shard, 1):
            run = agent.run(sample, make_tool_env(args.root, "train", sample.id))
            if args.planner == "gold":
                assert set(run.planned_apps) == set(sample.gold_apps), (sample.id, run.planned_apps, sample.gold_apps)
            if not run.error:
                assert run.transcript == sample.audio_text, (sample.id, "transcript not applied")
            runs.append(run)
            print(json.dumps({"rank": args.worker, "eval": f"{i}/100", "id": sample.id,
                              "focus": run.planned_apps, "calls": len(run.calls),
                              "error": run.error, "seconds": round(run.seconds, 2)}, ensure_ascii=False), flush=True)
        write_jsonl(args.out / f"pred_rank{args.worker}.jsonl", [r.submission() for r in runs])
        write_jsonl(args.out / f"runs_rank{args.worker}.jsonl", [r.to_dict() for r in runs])
        return
    started = time.monotonic()
    processes = []
    for rank in range(2):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(rank), TOKENIZERS_PARALLELISM="false",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--root", str(args.root),
               "--ids-file", str(args.ids_file), "--adapter", str(args.adapter),
               "--model", args.model, "--out", str(args.out), "--worker", str(rank), "--planner", args.planner]
        if args.transcripts:
            cmd.extend(["--transcripts", str(args.transcripts)])
        processes.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in processes]
    assert codes == [0, 0], codes
    predictions, runs = {}, {}
    for rank in range(2):
        for name, dest in (("pred", predictions), ("runs", runs)):
            rows = [json.loads(line) for line in (args.out / f"{name}_rank{rank}.jsonl").read_text().splitlines()]
            assert len(rows) == 100
            for row in rows:
                assert row["id"] not in dest
                dest[row["id"]] = row
    assert set(predictions) == set(runs) == set(ids)
    report = evaluate_predictions(samples, predictions, catalog, lambda sid: make_tool_env(args.root, "train", sid))
    report.update(planner=args.planner, gold_focus_all_apps=args.planner == "gold", top_k=top_k, shards=[100, 100],
                  adapter_scope="caller", adapter_source="lhgbao/lifemate-caller-ts-swce-val200-sft/7",
                  adapter_sha256=hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                  schema_style="ts", load_in_4bit=True, dtype="float16", max_input_tokens=8192,
                  seed=13, wall_seconds=time.monotonic() - started,
                  errors=sum(bool(r["error"]) for r in runs.values()))
    prefix = "asr_val200" if args.transcripts else "gold_val200"
    report["input_transcripts"] = "asr" if args.transcripts else "provided"
    if args.transcripts:
        report["transcripts_sha256"] = hashlib.sha256(args.transcripts.read_bytes()).hexdigest()
    (args.out / f"{prefix}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_jsonl(args.out / f"{prefix}_predictions.jsonl", [predictions[sid] for sid in ids])
    write_jsonl(args.out / f"{prefix}_runs.jsonl", [runs[sid] for sid in ids])
    print(json.dumps({k:v for k,v in report.items() if k != "details"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
