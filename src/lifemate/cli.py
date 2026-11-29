"""Command line interface for training-split verification, dev evaluation and submission."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from .asr import CommandTranscriber, FasterWhisperTranscriber
from .caller import Caller
from .catalog import Catalog
from .data import (
    FixedTranscripts,
    dataset_stats,
    find_data_root,
    find_validation_ids,
    load_samples,
    read_ids,
    read_transcript_file,
    stratified_dev_ids,
    catalog_path,
)
from .llm import AdapterView, MockBackend, TransformersBackend
from .planner import EmptyPlanner, GoldPlanner, Planner
from .runtime import AgentConfig, LifeMateAgent, make_tool_env
from .scoring import evaluate_predictions, replay_gold, score_prediction
from .text import unique_preserve


def _stdout_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _load_ids(args: argparse.Namespace) -> list[str] | None:
    ids: list[str] = []
    if getattr(args, "ids", None):
        ids.extend(x.strip() for x in str(args.ids).split(",") if x.strip())
    if getattr(args, "ids_file", None):
        ids.extend(read_ids(args.ids_file))
    return unique_preserve(ids) or None


def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", default=None, help="folder containing train/ and public_test/")
    p.add_argument("--split", default=None, help="split name (default: train for eval, public_test for predict)")
    p.add_argument("--ids", default=None, help="comma-separated sample ids")
    p.add_argument("--ids-file", default=None, help="JSON list or one id per line")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--max-reprompts", type=int, default=3)
    p.add_argument("--planner-max-history-chars", type=int, default=3200)
    p.add_argument("--caller-max-history-chars", type=int, default=10000)
    p.add_argument("--no-auto-read", action="store_true")
    p.add_argument("--no-auto-ask", action="store_true")
    p.add_argument("--save-traces", default=None, help="write full per-sample traces to this JSONL")
    p.add_argument("--quiet", action="store_true")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=["transformers", "mock"], default="transformers")
    p.add_argument("--model", default=os.environ.get("LIFEMATE_MODEL", "Qwen/Qwen3-4B-Instruct-2507"))
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--device", default=os.environ.get("LIFEMATE_DEVICE", "cuda"))
    p.add_argument("--dtype", default=os.environ.get("LIFEMATE_DTYPE", "bfloat16"))
    p.add_argument("--max-input-tokens", type=int, default=int(os.environ.get("LIFEMATE_MAX_INPUT_TOKENS", "15200")))
    p.add_argument("--adapter", default=os.environ.get("LIFEMATE_ADAPTER") or None)
    adapter_scope = p.add_mutually_exclusive_group()
    adapter_scope.add_argument("--planner-only-adapter", action="store_true",
                               help="use --adapter for the planner; keep the caller on the base model")
    adapter_scope.add_argument("--planner-base", action="store_true",
                               default=os.environ.get("LIFEMATE_PLANNER_BASE", "0") in {"1", "true", "True", "yes"},
                               help="disable the LoRA adapter for the planner only")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--planner-max-new-tokens", type=int, default=120)
    p.add_argument("--caller-max-new-tokens", type=int, default=320)
    p.add_argument("--planner", choices=["model", "gold", "empty"], default="model")
    p.add_argument("--mock-response", default='{"apps":[]}|{"action":"finish"}',
                   help="planner|caller fixed responses when --backend mock")


def _mock_stage(messages: Iterable[dict[str, str]]) -> str:
    """Route a mock completion by the system prompt, not by call order.

    Multiple samples share one backend, and a gold planner never calls the
    planner model, so a global call counter would misroute later requests.
    """
    for message in messages or []:
        if message.get("role") != "system":
            continue
        content = str(message.get("content") or "")
        if content.startswith("You are the planning stage"):
            return "planner"
        if content.startswith("You are the executive stage"):
            return "caller"
    return "caller"


def _build_backend(args: argparse.Namespace):
    if args.backend == "mock":
        parts = str(args.mock_response).split("|", 1)
        planner_raw = parts[0]
        caller_raw = parts[1] if len(parts) > 1 else '{"action":"finish"}'

        class MockPair:
            def complete(self, messages, settings):
                return planner_raw if _mock_stage(messages) == "planner" else caller_raw

        return MockPair()
    return TransformersBackend(
        args.model,
        tokenizer_name_or_path=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        max_input_tokens=args.max_input_tokens,
        adapter_path=getattr(args, "adapter", None),
        local_files_only=args.local_files_only,
    )


def _build_transcriber(args: argparse.Namespace):
    if getattr(args, "transcripts", None):
        return FixedTranscripts(read_transcript_file(args.transcripts))
    if getattr(args, "asr_command", None):
        return CommandTranscriber(args.asr_command, cache_path=getattr(args, "asr_cache", None))
    if getattr(args, "asr_model", None):
        return FasterWhisperTranscriber(
            args.asr_model,
            device=getattr(args, "asr_device", "cuda"),
            compute_type=getattr(args, "asr_compute_type", "float16"),
            cache_path=getattr(args, "asr_cache", None),
            local_files_only=getattr(args, "local_files_only", False),
        )
    return None


def _select_samples(args: argparse.Namespace, split: str):
    root = Path(args.root) if args.root else find_data_root()
    ids = _load_ids(args)
    all_samples = load_samples(root, split, ids=None if (ids or args.limit) else None)
    if ids:
        wanted = set(ids)
        samples = [s for s in all_samples if s.id in wanted]
        order = {sid: i for i, sid in enumerate(ids)}
        samples.sort(key=lambda s: order.get(s.id, 10**9))
    elif args.dev:
        chosen = stratified_dev_ids(all_samples, n=int(args.dev), seed=int(args.seed))
        wanted = set(chosen)
        order = {sid: i for i, sid in enumerate(chosen)}
        samples = [s for s in all_samples if s.id in wanted]
        samples.sort(key=lambda s: order.get(s.id, 10**9))
    else:
        samples = all_samples
    if args.limit is not None:
        samples = samples[: args.limit]
    return root, samples


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def cmd_stats(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else find_data_root()
    split = args.split or "train"
    samples = load_samples(root, split)
    stats = dataset_stats(samples)
    stats.update(
        {
            "root": str(root),
            "split": split,
            "catalog": str(catalog_path(root, split)),
            "has_labels": all(s.has_label for s in samples),
        }
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_dev_ids(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else find_data_root()
    split = args.split or "train"
    samples = load_samples(root, split)
    ids = stratified_dev_ids(samples, n=args.n, seed=args.seed)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ids, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else find_data_root()
    split = args.split or "train"
    _, samples = _select_samples(args, split)
    catalog = Catalog.load(catalog_path(root, split))
    env_factory = lambda sid: make_tool_env(root, split, sid)  # noqa: E731
    mismatches: list[dict[str, Any]] = []
    score_sum = 0.0
    for i, sample in enumerate(samples, 1):
        env, calls, target_hash = replay_gold(sample, env_factory)
        state = env.get_state()
        for app, final in (sample.label.get("final_state") or {}).items():
            if state.get(app) != final:
                mismatches.append({"id": sample.id, "app": app})
        score = score_prediction(sample.gold_calls, target_hash, sample.gold_calls, target_hash, catalog)
        score_sum += score.score
        if not args.quiet and (i % 100 == 0 or i == len(samples)):
            print(f"verified {i}/{len(samples)}", file=sys.stderr)
    summary = {
        "split": split,
        "samples": len(samples),
        "perfect_call_score": score_sum / len(samples) if samples else 0.0,
        "final_state_mismatches": len(mismatches),
        "examples": mismatches[:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not mismatches else 1


def _run_samples(args: argparse.Namespace, samples, root: Path, split: str, catalog: Catalog, transcriber) -> list[Any]:
    backend = _build_backend(args)
    if args.planner == "gold":
        planner = GoldPlanner(catalog, top_k=args.top_k)
    elif args.planner == "empty":
        planner = EmptyPlanner(catalog)
    else:
        planner_backend = (
            AdapterView(backend, enabled=False)
            if getattr(args, "planner_base", False) and not args.planner_only_adapter
            else backend
        )
        planner = Planner(
            planner_backend,
            catalog,
            top_k=args.top_k,
            max_new_tokens=args.planner_max_new_tokens,
            max_history_chars=args.planner_max_history_chars,
            seed=args.seed,
        )
    config = AgentConfig(
        top_k=args.top_k,
        max_steps=args.max_steps,
        max_reprompts=args.max_reprompts,
        auto_read=not args.no_auto_read,
        auto_ask=not args.no_auto_ask,
        max_history_chars=args.caller_max_history_chars,
        planner_max_history_chars=args.planner_max_history_chars,
    )
    caller = Caller(
        AdapterView(backend, enabled=False) if args.planner_only_adapter else backend,
        catalog,
        max_new_tokens=args.caller_max_new_tokens,
        max_history_chars=args.caller_max_history_chars,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    agent = LifeMateAgent(catalog, planner, caller, transcriber=transcriber, config=config)
    runs = []
    started = time.perf_counter()
    for i, sample in enumerate(samples, 1):
        env = make_tool_env(root, split, sample.id)
        run = agent.run(sample, env)
        runs.append(run)
        if not args.quiet:
            print(
                f"[{i}/{len(samples)}] {sample.id} plan={run.planned_apps} calls={len(run.calls)} "
                f"finished={run.finished} err={run.error or '-'} {run.seconds:.1f}s",
                file=sys.stderr,
            )
    if not args.quiet:
        print(f"total {time.perf_counter() - started:.1f}s", file=sys.stderr)
    return runs


def _planner_metrics(samples, runs) -> dict[str, Any]:
    by_id = {r.sample_id: r for r in runs}
    exact = 0
    covered_calls = 0
    total_calls = 0
    mean_focus_tools: list[int] = []
    for sample in samples:
        run = by_id.get(sample.id)
        planned = set(run.planned_apps if run else [])
        gold_apps = set(sample.gold_apps)
        if gold_apps <= planned:
            exact += 1
        installed = sample.installed_apps
        installed_tools = {
            tool_name
            for app_id, value in installed.items()
            for tool_name in ((value or {}).get("tools") or [])
        }
        focus = set(run.focus_apps if run else [])
        mean_focus_tools.append(
            sum(
                1
                for app_id, value in installed.items()
                if app_id in focus
                for _ in ((value or {}).get("tools") or [])
            )
        )
        for call in sample.gold_calls:
            total_calls += 1
            name = str(call.get("name") or "")
            if name == "sys.ask_missing_info":
                target = str((call.get("arguments") or {}).get("tool_name") or "")
                app = target.split(".", 1)[0]
            else:
                app = name.split(".", 1)[0]
            if app in planned:
                covered_calls += 1
    n = len(samples) or 1
    return {
        "planner_exact_app_set_coverage": exact / n,
        "planner_call_coverage": covered_calls / (total_calls or 1),
        "mean_focus_tools": sum(mean_focus_tools) / n,
    }


def _ensure_validation_ids(args: argparse.Namespace) -> Path | None:
    """Use the shared validation id file unless the caller chose a subset."""
    if any((getattr(args, "ids", None), getattr(args, "ids_file", None), getattr(args, "dev", None))):
        return None
    path = find_validation_ids(args.root or find_data_root())
    if path is not None:
        args.ids_file = str(path)
    return path


def cmd_eval(args: argparse.Namespace) -> int:
    validation_file = _ensure_validation_ids(args)
    root, samples = _select_samples(args, args.split or "train")
    split = args.split or "train"
    catalog = Catalog.load(catalog_path(root, split))
    transcriber = _build_transcriber(args)
    runs = _run_samples(args, samples, root, split, catalog, transcriber)
    predictions = {r.sample_id: r.submission() for r in runs}
    if args.output:
        _write_jsonl(args.output, predictions.values())
    if args.save_traces:
        _write_jsonl(args.save_traces, (r.to_dict() for r in runs))
    env_factory = lambda sid: make_tool_env(root, split, sid)  # noqa: E731
    report = evaluate_predictions(samples, predictions, catalog, env_factory)
    report.update(_planner_metrics(samples, runs))
    report["timing"] = {
        "total_seconds": sum(r.seconds for r in runs),
        "mean_seconds": sum(r.seconds for r in runs) / (len(runs) or 1),
        "max_seconds": max((r.seconds for r in runs), default=0.0),
    }
    report["errors"] = sum(1 for r in runs if r.error)
    if validation_file is not None:
        report["validation_ids_file"] = str(validation_file)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report.pop("details", None)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    split = args.split or "public_test"
    root, samples = _select_samples(args, split)
    catalog = Catalog.load(catalog_path(root, split))
    transcriber = _build_transcriber(args)
    if transcriber is None:
        # Train already has transcripts; public/private must provide one.
        if samples and not samples[0].audio_text:
            raise SystemExit(
                "This split has no audio_text. Pass --transcripts file.json, --asr-model, or --asr-command."
            )
    runs = _run_samples(args, samples, root, split, catalog, transcriber)
    output = Path(args.output)
    n = _write_jsonl(output, (r.submission() for r in runs))
    if args.save_traces:
        _write_jsonl(args.save_traces, (r.to_dict() for r in runs))
    summary = {
        "split": split,
        "samples": len(runs),
        "output": str(output),
        "empty_predictions": sum(1 for r in runs if not r.calls),
        "mean_calls": sum(len(r.calls) for r in runs) / (len(runs) or 1),
        "errors": sum(1 for r in runs if r.error),
        "finished": sum(1 for r in runs if r.finished),
        "mean_seconds": sum(r.seconds for r in runs) / (len(runs) or 1),
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lifemate", description="ZAC 2026 LifeMate planner/caller agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="print dataset statistics")
    p_stats.add_argument("--root", default=None)
    p_stats.add_argument("--split", default="train")
    p_stats.set_defaults(func=cmd_stats)

    p_dev = sub.add_parser("dev-ids", help="create a deterministic stratified dev id list")
    p_dev.add_argument("--root", default=None)
    p_dev.add_argument("--split", default="train")
    p_dev.add_argument("--n", type=int, default=100)
    p_dev.add_argument("--seed", type=int, default=13)
    p_dev.add_argument("--output", default=None)
    p_dev.set_defaults(func=cmd_dev_ids)

    p_verify = sub.add_parser("verify", help="replay labeled train calls and verify local scoring")
    p_verify.add_argument("--root", default=None)
    p_verify.add_argument("--split", default="train")
    p_verify.add_argument("--ids", default=None)
    p_verify.add_argument("--ids-file", default=None)
    p_verify.add_argument("--limit", type=int, default=None)
    p_verify.add_argument("--quiet", action="store_true")
    p_verify.set_defaults(func=cmd_verify)

    p_eval = sub.add_parser("eval", help="run the agent on labeled train/dev and score it")
    _add_common_run_args(p_eval)
    _add_model_args(p_eval)
    p_eval.add_argument("--dev", type=int, default=None, help="use a deterministic stratified dev subset")
    p_eval.add_argument("--transcripts", default=None)
    p_eval.add_argument("--asr-model", default=None)
    p_eval.add_argument("--asr-command", default=None)
    p_eval.add_argument("--asr-cache", default=None)
    p_eval.add_argument("--asr-device", default="cuda")
    p_eval.add_argument("--asr-compute-type", default="float16")
    p_eval.add_argument("--output", default="predictions.jsonl")
    p_eval.add_argument("--report", default="eval_report.json")
    p_eval.set_defaults(func=cmd_eval)

    p_predict = sub.add_parser("predict", help="run on public/private test and write submission.jsonl")
    _add_common_run_args(p_predict)
    _add_model_args(p_predict)
    p_predict.add_argument("--transcripts", default=None)
    p_predict.add_argument("--asr-model", default=None)
    p_predict.add_argument("--asr-command", default=None)
    p_predict.add_argument("--asr-cache", default=None)
    p_predict.add_argument("--asr-device", default="cuda")
    p_predict.add_argument("--asr-compute-type", default="float16")
    p_predict.add_argument("--output", default="submission.jsonl")
    p_predict.add_argument("--report", default="predict_report.json")
    p_predict.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    _stdout_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "dev"):
        args.dev = None
    return int(args.func(args))
