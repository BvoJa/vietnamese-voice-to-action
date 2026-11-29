"""Run the 100-id validation set as 2 processes, one per T4, then merge results.

Kaggle's `NvidiaTeslaT4` accelerator is GPU T4 x2. Each child process gets its own
`CUDA_VISIBLE_DEVICES`, its own half of the ids, and writes its own report. The
parent merges predictions/runs and re-aggregates scores, asserting all 100 ids
are present exactly once.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from threading import Thread
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
CODE = WORK / "code"
OUT = Path(os.environ.get("LIFEMATE_EVAL_OUT", str(WORK / "dual")))
MODEL_ID = os.environ.get("LIFEMATE_MODEL_ID") or "beyoru/Qwen3-4B-I-1209"
ADAPTER = os.environ.get("LIFEMATE_EVAL_ADAPTER")
TOP_K = int(os.environ.get("LIFEMATE_TOP_K", "4"))
SHARDS = 2


def find_root() -> Path:
    if os.environ.get("LIFEMATE_DATA_ROOT"):
        return Path(os.environ["LIFEMATE_DATA_ROOT"])
    candidates = [
        INPUT / "datasets" / "lhgbao" / "lifemate-train-val100",
        INPUT / "lifemate-train-val100",
        WORK / "data" / "train+public_test",
    ]
    for candidate in candidates:
        if (candidate / "train" / "train.jsonl").is_file():
            return candidate
    for path in INPUT.rglob("train.jsonl"):
        if path.parent.name == "train":
            return path.parent.parent
    raise FileNotFoundError("could not find train/train.jsonl under /kaggle/input")


def find_ids(root: Path) -> list[str]:
    if os.environ.get("LIFEMATE_IDS_FILE"):
        return [line.strip() for line in Path(os.environ["LIFEMATE_IDS_FILE"]).read_text().splitlines()
                if line.strip()]
    candidates = [
        INPUT / "lifemate-planner-src" / "validation_100_ids.txt",
        INPUT / "datasets" / "lhgbao" / "lifemate-planner-src" / "validation_100_ids.txt",
    ]
    for path in candidates:
        if path.is_file():
            return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = []
    for line in (root / "train" / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(json.loads(line)["id"])
    return ids


def split_ids(ids: list[str], shards: int) -> list[list[str]]:
    # Interleave so every shard sees a similar mix of apps.
    return [ids[index::shards] for index in range(shards)]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate(details: list[dict]) -> dict:
    """Same formulas as lifemate.scoring.aggregate, without importing the package."""
    n = len(details)
    if not n:
        return {"n": 0, "score": 0.0, "score_100": 0.0}
    mean = lambda values: sum(values) / n  # noqa: E731
    return {
        "n": n,
        "score": mean([row["score"] for row in details]),
        "score_100": 100.0 * mean([row["score"] for row in details]),
        "hash_accuracy": mean([1.0 if row["hash_ok"] else 0.0 for row in details]),
        "exact_calls": mean(
            [
                1.0
                if row["matched"] == row["gold"] == row["predicted"] and row["hash_ok"]
                else 0.0
                for row in details
            ]
        ),
        "empty_gold": sum(1 for row in details if row["empty_gold"]),
        "nonempty_gold": sum(1 for row in details if not row["empty_gold"]),
        "mean_predicted_calls": mean([row["predicted"] for row in details]),
        "mean_gold_calls": mean([row["gold"] for row in details]),
        "mean_matched_calls": mean([row["matched"] for row in details]),
    }


def merge_reports(reports: list[dict], ids: list[str], model_path: str) -> dict:
    details: list[dict] = []
    for report in reports:
        details.extend(report["details"])
    by_id = {row["id"]: row for row in details}
    assert len(by_id) == len(details), "duplicate sample ids across shards"
    assert set(by_id) == set(ids), f"merged ids mismatch: missing={set(ids) - set(by_id)}"
    assert len(by_id) == len(ids), f"expected {len(ids)} ids, got {len(by_id)}"

    n = len(details)
    sizes = [report["n"] for report in reports]
    assert sum(sizes) == n, f"shard sizes {sizes} do not add up to {n}"

    merged: dict = aggregate(details)
    for key in ("planner_exact_app_set_coverage", "mean_focus_tools"):
        merged[key] = sum(report.get(key, 0.0) * report["n"] for report in reports) / n
    gold_counts = [sum(row["gold"] for row in report["details"]) for report in reports]
    merged["planner_call_coverage"] = sum(
        report.get("planner_call_coverage", 0.0) * count for report, count in zip(reports, gold_counts)
    ) / (sum(gold_counts) or 1)
    merged["timing"] = {
        "total_seconds": sum(report["timing"]["total_seconds"] for report in reports),
        "mean_seconds": sum(report["timing"]["mean_seconds"] * report["n"] for report in reports) / n,
        "max_seconds": max(report["timing"]["max_seconds"] for report in reports),
    }
    merged["errors"] = sum(report.get("errors", 0) for report in reports)
    merged["details"] = sorted(details, key=lambda row: ids.index(row["id"]))
    merged["shards"] = {"model": MODEL_ID, "model_path": model_path, "sizes": sizes}
    merged["adapter"] = ADAPTER
    merged["adapter_scope"] = "planner" if ADAPTER else None
    merged["top_k"] = TOP_K
    return merged


def run_shard(root: Path, code_root: Path, tag: str, gpu: int, ids_file: Path, model_path: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_root)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable, "-m", "lifemate", "eval",
        "--root", str(root), "--split", "train",
        "--ids-file", str(ids_file),
        "--backend", "transformers",
        "--model", model_path,
        "--local-files-only",
        "--dtype", "float16",
        "--device", "cuda",
        "--max-input-tokens", "15200",
        "--top-k", str(TOP_K),
        "--output", str(OUT / f"pred_{tag}.jsonl"),
        "--save-traces", str(OUT / f"runs_{tag}.jsonl"),
        "--report", str(OUT / f"report_{tag}.json"),
    ]
    if ADAPTER:
        cmd.extend(["--adapter", ADAPTER, "--planner-only-adapter"])
    print(f"[{tag}] gpu={gpu} -> log_{tag}.txt", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    Thread(target=_stream, args=(proc, OUT / f"log_{tag}.txt", tag), daemon=True).start()
    return proc


def _stream(proc: subprocess.Popen, log_path: Path, tag: str) -> None:
    """Copy the shard's output to its log file and to the notebook log, line by line."""
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[{tag}] {line}", end="", flush=True)


def prepare_code() -> Path:
    """Return the directory to put on PYTHONPATH so `import lifemate` works."""
    if os.environ.get("LIFEMATE_CODE_ROOT"):
        root = Path(os.environ["LIFEMATE_CODE_ROOT"])
        assert (root / "lifemate" / "__init__.py").is_file(), root
        return root
    bases = [
        INPUT / "lifemate-planner-src",
        INPUT / "datasets" / "lhgbao" / "lifemate-planner-src",
    ]
    for base in bases:
        for root in (base / "lifemate", base):
            if (root / "lifemate" / "__init__.py").is_file():
                return root
        for path in (base / "lifemate.zip", base / "lifemate" / "lifemate.zip"):
            if path.is_file():
                return extract_zip(path)
    # /kaggle/input entries are symlinks, and Path.rglob does not follow them.
    for dirpath, dirnames, filenames in os.walk(INPUT, followlinks=True):
        if "lifemate.zip" in filenames:
            return extract_zip(Path(dirpath) / "lifemate.zip")
        if "lifemate" in dirnames and (Path(dirpath) / "lifemate" / "__init__.py").is_file():
            return Path(dirpath)
    listing = sorted(str(p) for p in INPUT.iterdir())
    raise FileNotFoundError(f"lifemate package not found under /kaggle/input; top level: {listing}")


def extract_zip(zip_path: Path) -> Path:
    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(CODE)
    assert (CODE / "lifemate" / "__init__.py").is_file(), f"unexpected zip layout from {zip_path}"
    return CODE


def main() -> None:
    CODE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    code_root = prepare_code()
    sys.path.insert(0, str(code_root))
    print("code:", code_root, flush=True)

    root = find_root()
    ids = find_ids(root)
    assert len(ids) == 100, f"expected 100 validation ids, got {len(ids)}"
    assert len(set(ids)) == len(ids), "duplicate validation ids"
    assert (root / "train" / "zaic_tools" / "__init__.py").is_file(), "missing evaluation tool environment"
    for sample_id in ids:
        assert (root / "train" / "train_environment" / sample_id / "state.json").is_file(), sample_id
    if ADAPTER:
        assert (Path(ADAPTER) / "adapter_config.json").is_file(), "missing planner adapter"

    shards = split_ids(ids, SHARDS)
    id_files = []
    for index, shard in enumerate(shards):
        path = OUT / f"ids_{index}.txt"
        path.write_text("\n".join(shard) + "\n", encoding="utf-8")
        id_files.append(path)
    print("root:", root, "| ids:", len(ids), "| shards:", [len(shard) for shard in shards], flush=True)

    from huggingface_hub import snapshot_download

    started = time.monotonic()
    model_path = snapshot_download(MODEL_ID, ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.ot"])
    print(f"model ready in {time.monotonic() - started:.1f}s: {model_path}", flush=True)

    started = time.monotonic()
    procs = [run_shard(root, code_root, f"gpu{gpu}", gpu, id_files[gpu], model_path) for gpu in range(SHARDS)]
    exit_codes = [proc.wait() for proc in procs]
    for gpu, code in enumerate(exit_codes):
        if code != 0:
            tail = (OUT / f"log_gpu{gpu}.txt").read_text(encoding="utf-8")[-3000:]
            raise SystemExit(f"shard gpu{gpu} failed rc={code}\n{tail}")
    print(f"both shards finished in {time.monotonic() - started:.1f}s", flush=True)

    reports = [json.loads((OUT / f"report_gpu{gpu}.json").read_text(encoding="utf-8")) for gpu in range(SHARDS)]
    merged = merge_reports(reports, ids, model_path)

    predictions = {row["id"]: row for gpu in range(SHARDS) for row in load_jsonl(OUT / f"pred_gpu{gpu}.jsonl")}
    runs = {row["id"]: row for gpu in range(SHARDS) for row in load_jsonl(OUT / f"runs_gpu{gpu}.jsonl")}
    assert set(predictions) == set(ids), "predictions missing ids"
    assert set(runs) == set(ids), "runs missing ids"

    merged["wall_seconds"] = time.monotonic() - started
    merged["planner_parsed"] = sum(1 for run in runs.values() if (run.get("planner") or {}).get("parsed")) / len(ids)
    merged["finished"] = sum(1 for run in runs.values() if run.get("finished"))

    (OUT / "val100_dual_report.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, rows in (("val100_dual_predictions.jsonl", predictions), ("val100_dual_runs.jsonl", runs)):
        (OUT / name).write_text(
            "".join(json.dumps(rows[sid], ensure_ascii=False) + "\n" for sid in ids), encoding="utf-8"
        )

    print(json.dumps({key: value for key, value in merged.items() if key != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
