"""Free-generation planner evaluation; no gold targets enter model inputs."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time

from .prompts import render_nonthinking_prompt


def score_prediction(raw_text, gold_apps, installed_apps, top_k, truncated=False):
    try:
        obj = json.loads(raw_text.strip())
    except (ValueError, TypeError):
        obj = None
    valid = (isinstance(obj, dict) and set(obj) == {"apps"}
             and isinstance(obj["apps"], list) and all(isinstance(a, str) for a in obj["apps"]))
    predicted = obj["apps"] if valid else []
    pred, gold = set(predicted), set(gold_apps)
    duplicates = sorted(a for a, count in Counter(predicted).items() if count > 1)
    uninstalled = sorted(pred - set(installed_apps))
    over_top_k = len(predicted) > top_k
    scorable = valid and not truncated
    return {
        "raw_text": raw_text, "gold_apps": list(gold_apps), "predicted_apps": predicted,
        "json_valid": valid, "truncated": truncated,
        "duplicate_apps": duplicates, "uninstalled_apps": uninstalled, "over_top_k": over_top_k,
        "exact": scorable and not duplicates and not over_top_k and pred == gold,
        "full_coverage": scorable and bool(gold) and gold <= pred,
        "missing_apps": sorted(gold - pred), "extra_apps": sorted(pred - gold),
    }


def _summary(rows):
    n = len(rows)
    # Malformed/truncated outputs earn no true positives. Unknown app ids count as false positives.
    pairs = [(set(r["predicted_apps"]) if r["json_valid"] and not r["truncated"] else set(),
              set(r["gold_apps"])) for r in rows]
    matched = sum(len(pred & gold) for pred, gold in pairs)
    predicted = sum(len(pred) for pred, _ in pairs)
    gold = sum(len(target) for _, target in pairs)
    nonempty = [r for r in rows if r["gold_apps"]]
    empty = [r for r in rows if not r["gold_apps"]]
    ratio = lambda a, b: a / b if b else None
    return {
        "n": n, "nonempty_gold": len(nonempty), "empty_gold": len(empty),
        "exact_app_set_accuracy": ratio(sum(r["exact"] for r in rows), n),
        "app_precision_micro": matched / predicted if predicted else 0.0,
        "app_recall_micro": matched / gold if gold else 0.0,
        "app_f1_micro": 2 * matched / (predicted + gold) if predicted + gold else 0.0,
        "full_app_coverage": ratio(sum(r["full_coverage"] for r in nonempty), len(nonempty)),
        "empty_request_accuracy": ratio(sum(r["exact"] for r in empty), len(empty)),
        "false_empty_rate": ratio(sum(r["json_valid"] and not r["truncated"] and not r["predicted_apps"]
                                      for r in nonempty), len(nonempty)),
        "json_validity_rate": ratio(sum(r["json_valid"] for r in rows), n),
        "uninstalled_app_rate": ratio(sum(bool(r["uninstalled_apps"]) for r in rows), n),
        "duplicate_app_rate": ratio(sum(bool(r["duplicate_apps"]) for r in rows), n),
        "over_top_k_rate": ratio(sum(r["over_top_k"] for r in rows), n),
        "truncation_rate": ratio(sum(r["truncated"] for r in rows), n),
    }


def aggregate(rows):
    result = _summary(rows)
    seconds = sorted(r["seconds"] for r in rows)
    result["latency_seconds"] = {"median": statistics.median(seconds) if seconds else None,
                                 "p95": seconds[math.ceil(0.95 * len(seconds)) - 1] if seconds else None,
                                 "total": sum(seconds)}
    result["tokens"] = {key: {"total": sum(r[key] for r in rows),
                              "mean": statistics.mean(r[key] for r in rows) if rows else None}
                       for key in ("input_tokens", "output_tokens")}
    result["by_gold_app_count"] = {str(count): _summary([r for r in rows if len(set(r["gold_apps"])) == count])
                                    for count in sorted({len(set(r["gold_apps"])) for r in rows})}
    result["by_history"] = {name: _summary([r for r in rows if r["has_history"] == present])
                            for name, present in (("with_history", True), ("without_history", False))}
    result["per_app"] = {}
    apps = sorted({app for r in rows for app in r["gold_apps"] + r["predicted_apps"]})
    for app in apps:
        support = sum(app in r["gold_apps"] for r in rows)
        predicted = sum(app in r["predicted_apps"] and r["json_valid"] and not r["truncated"] for r in rows)
        matched = sum(app in r["gold_apps"] and app in r["predicted_apps"]
                      and r["json_valid"] and not r["truncated"] for r in rows)
        result["per_app"][app] = {"support": support, "predicted": predicted, "matched": matched,
                                  "precision": matched / predicted if predicted else 0.0,
                                  "recall": matched / support if support else 0.0,
                                  "f1": 2 * matched / (support + predicted) if support + predicted else 0.0}
    return result


def generate_prediction(model, tokenizer, messages, max_length, max_new_tokens=120):
    import torch

    tok = getattr(tokenizer, "tokenizer", tokenizer)
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    prompt = render_nonthinking_prompt(tokenizer, messages)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    input_tokens = inputs["input_ids"].shape[-1]
    budget = min(max_new_tokens, max_length - input_tokens)
    if budget <= 0:
        raise ValueError("Planner prompt leaves no space for generation; increase --max-length")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=budget, do_sample=False, num_beams=1,
                                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                use_cache=True, synced_gpus=False)
    generated = output[0, input_tokens:]
    token_ids = generated.tolist()
    text = tok.decode(generated, skip_special_tokens=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"raw_text": text, "seconds": time.perf_counter() - started,
            "input_tokens": input_tokens, "output_tokens": len(token_ids),
            "truncated": len(token_ids) >= budget and token_ids[-1] != tok.eos_token_id}


def validate_planner(examples, samples_by_id, generate, output_dir, top_k, metadata):
    rows = []
    with (output_dir / "planner_validation_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i, example in enumerate(examples, 1):
            # Only messages are passed to generation; target is used after the prediction.
            generated = generate(example.messages)
            sample = samples_by_id[example.sample_id]
            row = score_prediction(generated["raw_text"], json.loads(example.target)["apps"],
                                   sample.installed_apps, top_k, generated["truncated"])
            row.update(id=example.sample_id, has_history=bool(sample.history),
                       **{key: generated[key] for key in ("seconds", "input_tokens", "output_tokens")})
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[planner validation {i}/{len(examples)}] {example.sample_id} exact={row['exact']}", flush=True)
    metrics = {**aggregate(rows), **metadata, "top_k": top_k, "fallback": False,
               "decoding": {"do_sample": False, "max_new_tokens": 120, "thinking": False}}
    (output_dir / "planner_validation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def merge_validation_shards(examples, output_dir, world_size, top_k, metadata):
    """Merge independent GPU predictions exactly once in the fixed split order."""
    by_id = {}
    for rank in range(world_size):
        path = output_dir / f"validation_rank{rank}/planner_validation_predictions.jsonl"
        shard = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if [row["id"] for row in shard] != [ex.sample_id for ex in examples[rank::world_size]]:
            raise ValueError(f"Validation shard {rank} has missing, duplicate or misplaced IDs")
        for row in shard:
            if row["id"] in by_id:
                raise ValueError(f"Duplicate validation prediction: {row['id']}")
            by_id[row["id"]] = row
    expected = [example.sample_id for example in examples]
    if len(set(expected)) != len(expected) or set(by_id) != set(expected):
        raise ValueError("Merged validation IDs do not match the requested split")
    rows = [by_id[sid] for sid in expected]
    (output_dir / "planner_validation_predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    metrics = {**aggregate(rows), **metadata, "top_k": top_k, "fallback": False,
               "decoding": {"do_sample": False, "max_new_tokens": 120, "thinking": False}}
    (output_dir / "planner_validation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
