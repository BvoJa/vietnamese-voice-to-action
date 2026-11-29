"""Run four fixed public-test shards with the trained Planner and Caller adapters."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from eval_caller_gold_val200 import with_asr_text
from lifemate.caller import Caller
from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples
from lifemate.planner import PlanDecision, Planner
from lifemate.runtime import AgentConfig, LifeMateAgent, make_tool_env


class NamedAdapterBackend:
    """Select exactly one trained adapter on the shared base for each stage."""

    def __init__(self, backend, name):
        self.backend, self.name = backend, name

    def complete(self, messages, settings):
        self.backend.model.set_adapter(self.name)
        assert self.backend.model.active_adapters == [self.name]
        self.backend.model.eval()
        return self.backend.complete(messages, settings)


class CachedPlanner:
    """Reuse the previous Planner decisions when comparing only Caller checkpoints."""

    def __init__(self, decisions):
        self.decisions = decisions

    def plan(self, prepared):
        decision = self.decisions[prepared.id]
        apps = decision["apps"]
        assert len(apps) == len(set(apps)) <= 5
        assert set(apps) <= set(prepared.sample.installed_apps)
        return PlanDecision(apps=list(apps), parsed=decision["parsed"], fallback=decision["fallback"])


def shard_ids(ids, rank):
    if rank not in range(4) or len(ids) != len(set(ids)):
        raise ValueError("Expected a valid rank and unique IDs")
    return ids[rank::4]


def planner_inference_key(key):
    return key.replace("base_model.model.model.language_model.", "base_model.model.model.", 1)


def validate_submission(rows, ids, root):
    """Require complete IDs, official record shape and replayable final state hashes."""
    assert [r["id"] for r in rows] == ids, "Missing, duplicate or out-of-order IDs"
    for row in rows:
        assert set(row) == {"id", "tool_calls", "state_hash"}, row["id"]
        assert isinstance(row["tool_calls"], list), row["id"]
        assert re.fullmatch(r"[0-9a-f]{64}", row["state_hash"]), row["id"]
        env = make_tool_env(root, "public_test", row["id"])
        for call in row["tool_calls"]:
            assert set(call) == {"name", "arguments"}, (row["id"], call)
            assert isinstance(call["name"], str) and isinstance(call["arguments"], dict)
            env.call(call["name"], call["arguments"])
        assert env.get_state_hash() == row["state_hash"], (row["id"], "State replay mismatch")
        assert env.get_tool_calls() == row["tool_calls"], (row["id"], "Call replay mismatch")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def load_checked_backend(model, planner_adapter, caller_adapter):
    from lifemate.llm import TransformersBackend
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch

    backend = TransformersBackend(model, device="cuda:0", dtype="float16", max_input_tokens=8192,
                                  attn_implementation="sdpa", load_in_4bit=True,
                                  local_files_only=True)
    # Unsloth saved the multimodal wrapper; the Caller runtime loads its text backbone.
    mapping = {r"^model\.language_model\.": "model."}
    backend.model = PeftModel.from_pretrained(backend.model, str(caller_adapter), key_mapping=mapping)
    backend._peft_model = backend.model
    adapters = [("default", caller_adapter)]
    if planner_adapter is not None:
        backend.model.load_adapter(str(planner_adapter), adapter_name="planner", is_trainable=False,
                                   key_mapping=mapping)
        adapters.append(("planner", planner_adapter))
    for name, path in adapters:
        expected = load_file(str(path / "adapter_model.safetensors"))
        expected = {planner_inference_key(key): tensor for key, tensor in expected.items()}
        actual = get_peft_model_state_dict(backend.model, adapter_name=name)
        assert set(actual) == set(expected), (name, "Adapter tensor names mismatch")
        for key, tensor in expected.items():
            assert torch.isfinite(tensor).all(), (name, key)
            assert torch.equal(actual[key].detach().cpu().to(tensor.dtype), tensor), (name, key)
        print(json.dumps({"adapter": name, "verified_tensors": len(actual),
                          "parameters": sum(t.numel() for t in expected.values())}), flush=True)
    backend.model.eval()
    return backend


def worker(args, samples):
    cache_path = args.bundle / "cached_plans.json"
    cached_plans = json.loads(cache_path.read_text()) if cache_path.exists() else None
    if cached_plans is not None:
        assert set(cached_plans) == {s.id for s in samples}
    backend = load_checked_backend(args.model, None if cached_plans is not None else args.bundle / "planner_adapter",
                                   args.bundle / "caller_adapter")
    catalog = Catalog.load(catalog_path(args.root, "public_test"))
    planner = (CachedPlanner(cached_plans) if cached_plans is not None else
               Planner(NamedAdapterBackend(backend, "planner"), catalog, top_k=5,
                       max_new_tokens=120, max_history_chars=3200, seed=13))
    caller = Caller(NamedAdapterBackend(backend, "default"), catalog, max_new_tokens=160,
                    max_history_chars=10000, max_steps=10, seed=13, schema_style="ts")
    agent = LifeMateAgent(catalog, planner, caller,
                         config=AgentConfig(top_k=5, max_steps=10, max_reprompts=2,
                                            auto_read=True, auto_ask=True, max_history_chars=10000,
                                            planner_max_history_chars=3200))
    shard = samples[args.worker::4]
    transcript_map = json.loads((args.bundle / "transcripts.json").read_text())
    assert set(transcript_map) == {s.id for s in samples}
    output = args.out / f"runs_rank{args.worker}.jsonl"
    # Resume only complete sample records; model/audio provenance is checked by the notebook.
    old = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    assert [r["id"] for r in old] == [s.id for s in shard[:len(old)]]
    with output.open("a") as stream:
        for i, raw_sample in enumerate(shard[len(old):], len(old) + 1):
            sample = with_asr_text(raw_sample, transcript_map[raw_sample.id])
            run = agent.run(sample, make_tool_env(args.root, "public_test", sample.id))
            assert run.transcript == sample.audio_text, (sample.id, "ASR mapping not applied")
            if cached_plans is not None:
                assert run.planned_apps == cached_plans[sample.id]["apps"], (sample.id, "Planner changed")
            assert not run.error and not run.planner.get("error"), (sample.id, run.error, run.planner)
            stream.write(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps({"rank": args.worker, "progress": f"{i}/{len(shard)}", "id": sample.id,
                              "apps": run.planned_apps, "calls": len(run.calls), "finished": run.finished,
                              "seconds": round(run.seconds, 2)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", type=int, choices=(0, 1), required=True)
    parser.add_argument("--worker", type=int, choices=range(4))
    args = parser.parse_args()
    args.root = args.bundle / "data"
    samples = load_samples(args.root, "public_test")
    ids = [s.id for s in samples]
    assert len(ids) == len(set(ids)) == 634
    assert [len(shard_ids(ids, rank)) for rank in range(4)] == [159, 159, 158, 158]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        assert args.worker in (args.group * 2, args.group * 2 + 1)
        return worker(args, samples)
    started = time.monotonic()
    processes = []
    for device in range(2):
        rank = args.group * 2 + device
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
        command = [sys.executable, str(Path(__file__).resolve()), "--bundle", str(args.bundle),
                   "--model", args.model, "--out", str(args.out), "--group", str(args.group),
                   "--worker", str(rank)]
        processes.append(subprocess.Popen(command, env=env))
    try:
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("One inference shard failed; stopping its peer")
            time.sleep(2)
        assert all(p.returncode == 0 for p in processes)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)
    runs = []
    for rank in (args.group * 2, args.group * 2 + 1):
        rows = list(map(json.loads, (args.out / f"runs_rank{rank}.jsonl").read_text().splitlines()))
        assert [r["id"] for r in rows] == shard_ids(ids, rank)
        runs.extend(rows)
    by_id = {r["id"]: r for r in runs}
    expected = [sid for i, sid in enumerate(ids) if i % 4 in (args.group * 2, args.group * 2 + 1)]
    predictions = [{"id": sid, "tool_calls": by_id[sid]["calls"], "state_hash": by_id[sid]["state_hash"]}
                   for sid in expected]
    validate_submission(predictions, expected, args.root)
    write_jsonl(args.out / f"submission_group{args.group}.jsonl", predictions)
    inputs = json.loads((args.bundle / "manifest.json").read_text())
    manifest = {"group": args.group, "samples": len(predictions), "ranks": [args.group * 2, args.group * 2 + 1],
                "top_k": 5, "schema": "ts", "base_dtype": "float16", "base_quantization": "NF4",
                "planner_source": "solitudeshu/lifemate-planner-ts-unsloth-sft/1:checkpoint-200",
                "caller_source": inputs["caller_source"],
                "planner_mode": inputs.get("planner_mode", "model"),
                "errors": sum(bool(r["error"]) for r in runs), "finished": sum(r["finished"] for r in runs),
                "empty_predictions": sum(not r["calls"] for r in runs), "replay_verified": True,
                "wall_seconds": time.monotonic() - started,
                "input_manifest_sha256": hashlib.sha256((args.bundle / "manifest.json").read_bytes()).hexdigest()}
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
