"""Export auditable Caller evaluation errors, replayed states and evidence-based groups."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples
from lifemate.runtime import make_tool_env
from lifemate.scoring import calls_match


def exact_pairs(predicted, gold, catalog):
    """Recover the scorer's maximum matching independently of the state-hash gate."""
    owner = {}
    def augment(i, seen):
        for j, call in enumerate(gold):
            if j in seen or not calls_match(predicted[i], call, catalog):
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False
    for i in range(len(predicted)):
        augment(i, set())
    return sorted((i, j) for j, i in owner.items())


def differences(gold, predicted, path="$"):
    if type(gold) is not type(predicted):
        return [{"path": path, "gold": gold, "predicted": predicted}]
    if isinstance(gold, dict):
        out = []
        for key in sorted(gold.keys() | predicted.keys()):
            if key not in gold or key not in predicted:
                out.append({"path": f"{path}.{key}", "gold_present": key in gold,
                            "predicted_present": key in predicted, "gold": gold.get(key), "predicted": predicted.get(key)})
            else:
                out.extend(differences(gold[key], predicted[key], f"{path}.{key}"))
        return out
    if isinstance(gold, list):
        if len(gold) != len(predicted):
            return [{"path": path, "gold": gold, "predicted": predicted}]
        return [d for i, (a, b) in enumerate(zip(gold, predicted)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if gold == predicted else [{"path": path, "gold": gold, "predicted": predicted}]


def replay(root, sample_id, calls):
    env = make_tool_env(root, "train", sample_id)
    trace = []
    for i, call in enumerate(calls, 1):
        result = env.call(call["name"], call.get("arguments") or {})
        trace.append({"step": i, "tool": call["name"], "arguments": call.get("arguments") or {}, "result": result})
    from zaic_tools.utils import canon
    return env.get_state_hash(), canon(env.get_state()), trace


def call_kind(call, catalog):
    tool = catalog.tools.get(call.get("name"))
    return tool.kind if tool else "unknown"


def classify(sample, run, score, predicted, catalog):
    gold = sample.gold_calls
    pairs = exact_pairs(predicted, gold, catalog)
    missing = [i for i in range(len(gold)) if i not in {j for _, j in pairs}]
    extra = [i for i in range(len(predicted)) if i not in {j for j, _ in pairs}]
    # Pair remaining same-name calls for explanation only; do not change scoring.
    arg_pairs = []
    for gi in list(missing):
        candidates = [pi for pi in extra if predicted[pi]["name"] == gold[gi]["name"]]
        if not candidates:
            continue
        pi = min(candidates, key=lambda i: (len(differences(gold[gi].get("arguments", {}), predicted[i].get("arguments", {}))), i))
        missing.remove(gi); extra.remove(pi)
        arg_pairs.append({"gold_index": gi, "predicted_index": pi, "tool": gold[gi]["name"],
                          "differences": differences(gold[gi].get("arguments", {}), predicted[pi].get("arguments", {}))})
    gaps = sorted(set(sample.gold_apps) - set(run["planned_apps"]))
    tags, evidence = set(), []
    if gaps:
        tags.add("planner_gold_app_gap")
        evidence.append({"type": "planner_gold_app_gap", "apps": gaps, "note": "Observed focus gap; not proof that Caller could not recover through fallback tools."})
    if missing:
        tags.add("missing_gold_calls")
    if extra:
        tags.add("extra_predicted_calls")
    missing_writes = [i for i in missing if call_kind(gold[i], catalog) == "write"]
    extra_writes = [i for i in extra if call_kind(predicted[i], catalog) == "write"]
    if missing_writes: tags.add("missing_gold_writes")
    if extra_writes: tags.add("extra_predicted_writes")
    ask_gold = [c for c in gold if c["name"] == "sys.ask_missing_info"]
    ask_pred = [c for c in predicted if c["name"] == "sys.ask_missing_info"]
    if ask_gold != ask_pred: tags.add("ask_decision_mismatch")
    if arg_pairs: tags.add("argument_mismatch")
    for pair in arg_pairs:
        for diff in pair["differences"]:
            key = diff["path"].split(".")[-1].split("[")[0]
            if key.endswith("_id") or key in {"to", "cc", "phone", "phone_number", "tracking_id", "attendees"}:
                tags.add("entity_or_recipient_mismatch")
            if key in {"time", "start", "end", "date", "schedule_time", "due", "date_from", "date_to"}:
                tags.add("time_or_date_mismatch")
            if key in {"amount", "minutes", "passengers", "steps", "threshold_kwh", "brightness", "quantity"}:
                tags.add("numeric_mismatch")
            if "gold_present" in diff: tags.add("argument_key_set_mismatch")
            if key in {"content", "title", "body", "subject", "note", "label"}: tags.add("free_text_mismatch")
    for gi in missing:
        evidence.append({"type": "missing_gold_call", "gold_index": gi, "call": gold[gi]})
    for pi in extra:
        evidence.append({"type": "extra_predicted_call", "predicted_index": pi, "call": predicted[pi]})
    evidence.extend({"type": "argument_difference", **p} for p in arg_pairs)
    unresolved_gap = any(gold[i]["name"].split(".")[0] in gaps for i in missing)
    if score["hash_ok"] and not arg_pairs:
        if not missing and extra and all(call_kind(predicted[i], catalog) == "read" for i in extra):
            tags.add("only_extra_read_calls")
        if not extra and missing and all(call_kind(gold[i], catalog) == "read" for i in missing):
            tags.add("only_missing_read_calls")
    if not score["hash_ok"]: tags.add("final_state_mismatch")
    if score["hash_ok"]:
        primary = "same_state_call_contract"
    elif unresolved_gap:
        primary = "focus_gap_and_missing_actions"
    elif "entity_or_recipient_mismatch" in tags:
        primary = "entity_or_recipient_grounding"
    elif {"time_or_date_mismatch", "numeric_mismatch"} & tags:
        primary = "time_or_numeric_reasoning"
    elif "ask_decision_mismatch" in tags:
        primary = "ask_policy"
    else:
        primary = "tool_choice_or_incomplete_workflow"
    return {"primary_group": primary, "tags": sorted(tags), "evidence": evidence,
            "planner_missing_gold_apps": gaps, "exact_call_pairs": pairs,
            "matched_calls_ignoring_hash": len(pairs), "argument_pairs": arg_pairs,
            "unmatched_gold_indices": missing, "unmatched_predicted_indices": extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("train+public_test"))
    parser.add_argument("--out", type=Path, default=Path("reports/caller_v7_val200_error_analysis"))
    args = parser.parse_args()
    artifacts = args.out / "artifacts"
    report = json.loads((artifacts / "dev_report.json").read_text())
    runs = [json.loads(l) for l in (artifacts / "dev_runs.jsonl").read_text().splitlines() if l.strip()]
    predictions = [json.loads(l) for l in (artifacts / "dev_predictions.jsonl").read_text().splitlines() if l.strip()]
    scores = report["dev_evaluation"]["details"]
    expected = [s.strip() for s in Path("split.txt").read_text().splitlines() if s.strip()]
    assert len(expected) == len(set(expected)) == 200
    for rows in (runs, predictions, scores):
        assert len(rows) == 200 and {r["id"] for r in rows} == set(expected)
    runs = {r["id"]: r for r in runs}; predictions = {r["id"]: r for r in predictions}; scores = {r["id"]: r for r in scores}
    samples = {s.id: s for s in load_samples(args.root, "train")}
    catalog = Catalog.load(catalog_path(args.root, "train"))
    cases, index, coverage = [], [], Counter()
    for sid in expected:
        sample, run, prediction, score = samples[sid], runs[sid], predictions[sid], scores[sid]
        assert run["calls"] == prediction["tool_calls"] and run["state_hash"] == prediction["state_hash"]
        gold_hash, gold_state, gold_trace = replay(args.root, sid, sample.gold_calls)
        pred_hash, pred_state, pred_trace = replay(args.root, sid, prediction["tool_calls"])
        assert pred_hash == prediction["state_hash"], (sid, "prediction replay hash mismatch")
        assert (gold_hash == pred_hash) == score["hash_ok"], (sid, "gold replay hash mismatch")
        assert score["gold"] == len(sample.gold_calls) and score["predicted"] == len(prediction["tool_calls"])
        independent_matched = len(exact_pairs(prediction["tool_calls"], sample.gold_calls, catalog))
        if score["hash_ok"] and sample.gold_calls and prediction["tool_calls"]:
            assert independent_matched == score["matched"], (sid, "call matching mismatch")
        exact = score["hash_ok"] and score["matched"] == score["gold"] == score["predicted"]
        gap = sorted(set(sample.gold_apps) - set(run["planned_apps"]))
        coverage["all_with_focus_gap"] += bool(gap)
        coverage["failed_with_focus_gap"] += bool(gap) and not exact
        row = {"id": sid, "exact": exact, **score, "matched_ignoring_hash": len(exact_pairs(prediction["tool_calls"], sample.gold_calls, catalog)), "primary_group": "correct", "tags": ""}
        if not exact:
            analysis = classify(sample, run, score, prediction["tool_calls"], catalog)
            row.update(primary_group=analysis["primary_group"], tags=";".join(analysis["tags"]))
            case = {"id": sid, "metrics": score, "request": run["transcript"], "context": sample.context,
                    "history": sample.history, "gold_apps": sample.gold_apps,
                    "planned_apps": run["planned_apps"], "final_focus_apps": run["focus_apps"],
                    "planner": run["planner"], "gold_tool_calls": sample.gold_calls,
                    "predicted_tool_calls": prediction["tool_calls"], "gold_execution_trace": gold_trace,
                    "runtime_execution_trace": run["trace"], "predicted_replay_trace": pred_trace,
                    "raw_outputs": run["raw_outputs"], "notes": run["notes"], "runtime_error": run["error"],
                    "gold_state_hash": gold_hash, "predicted_state_hash": pred_hash,
                    "canonical_state_differences": differences(gold_state, pred_state), **analysis}
            cases.append(case)
        index.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    case_dir = args.out / "cases"; case_dir.mkdir(exist_ok=True)
    for case in cases:
        (case_dir / f'{case["id"]}.json').write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")
    (args.out / "failed_examples.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    with (args.out / "all_200.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(index[0]));writer.writeheader();writer.writerows(index)
    groups, tags = Counter(c["primary_group"] for c in cases), Counter(t for c in cases for t in c["tags"])
    summary = {"source": "lhgbao/lifemate-caller-ts-swce-val200-sft/7", "total": 200,
               "exact": 200 - len(cases), "failed": len(cases), "state_wrong": sum(not c["metrics"]["hash_ok"] for c in cases),
               "same_state_calls_differ": sum(c["metrics"]["hash_ok"] for c in cases),
               "replay_verified": 200, "primary_groups": dict(groups), "overlapping_tags": dict(tags),
               "planner_coverage": dict(coverage),
               "matched_calls_ignoring_hash": sum(r["matched_ignoring_hash"] for r in index),
               "runtime_errors": sum(bool(r["error"]) for r in runs.values()),
               "classification_note": "Evidence-based triage; labels can overlap, primary groups are exclusive. Focus gaps are associations, not counterfactual proof of Planner causality. Same-name argument pairing is explanatory, exact pairs use scorer matching.",
               "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.glob('*') if p.is_file()}}
    membership = {group: [c["id"] for c in cases if c["primary_group"] == group] for group in groups}
    (args.out / "groups.json").write_text(json.dumps(membership, ensure_ascii=False, indent=2) + "\n")
    for case in cases:
        def block(value):
            return "```json\n" + json.dumps(value, ensure_ascii=False, indent=2) + "\n```\n"
        text = f'# {case["id"]}\n\n{case["request"]}\n\n'
        text += f'Primary group: `{case["primary_group"]}`. Hash correct: `{case["metrics"]["hash_ok"]}`.\n\n'
        text += '## Evidence\n\n' + block(case["evidence"])
        text += '## Gold tool calls\n\n' + block(case["gold_tool_calls"])
        text += '## Predicted tool calls\n\n' + block(case["predicted_tool_calls"])
        text += '## Gold execution trace (replayed)\n\n' + block(case["gold_execution_trace"])
        text += '## Actual runtime execution trace\n\n' + block(case["runtime_execution_trace"])
        text += '## Canonical state differences\n\n' + block(case["canonical_state_differences"])
        text += '## Caller raw outputs\n\n' + block(case["raw_outputs"])
        text += f'\nFull context/history/planner metadata: [{case["id"]}.json]({case["id"]}.json).\n'
        (case_dir / f'{case["id"]}.md').write_text(text)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "input_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
