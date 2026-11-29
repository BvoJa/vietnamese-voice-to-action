"""Smoke-test the planner/caller agent on a small stratified train dev set.

This kernel only uses the supplied train package and code. It does not write or
redistribute any competition data.
"""
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK = Path("/kaggle/working")
CODE = WORK / "code"
CODE.mkdir(parents=True, exist_ok=True)
SRC_CANDIDATES = [
    Path("/kaggle/input/lifemate-planner-src"),
    Path("/kaggle/input/datasets/lhgbao/lifemate-planner-src"),
    Path("/kaggle/input/datasets/amnpham/lifemate-planner-src"),
]
SRC = next((p for p in SRC_CANDIDATES if p.is_dir()), SRC_CANDIDATES[0])
PKG = CODE / "lifemate"
PKG.mkdir(parents=True, exist_ok=True)
zip_candidates = [SRC / "lifemate.zip", SRC / "lifemate" / "lifemate.zip"]
zip_path = next((p for p in zip_candidates if p.is_file()), None)
if zip_path is None:
    zip_path = next(iter(sorted(Path("/kaggle/input").rglob("lifemate.zip"))), None)
    if zip_path is not None:
        SRC = zip_path.parent
print("input tree:", sorted(str(p) for p in Path("/kaggle/input").iterdir()), flush=True)
print("src tree:", sorted(str(p) for p in SRC.rglob("*"))[:80], flush=True)
if zip_path is not None:
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(CODE)
else:
    import shutil

    found = sorted(SRC.rglob("*.py"))
    print("dataset python files:", [str(p) for p in found], flush=True)
    for source in found:
        shutil.copy2(source, PKG / source.name)
print("package files:", sorted(p.name for p in PKG.glob("*.py")), flush=True)
sys.path.insert(0, str(CODE))

import torch  # noqa: E402

from lifemate.caller import Caller  # noqa: E402
from lifemate.catalog import Catalog  # noqa: E402
from lifemate.data import catalog_path, load_samples, stratified_dev_ids  # noqa: E402
from lifemate.llm import TransformersBackend  # noqa: E402
from lifemate.planner import Planner  # noqa: E402
from lifemate.runtime import AgentConfig, LifeMateAgent, make_tool_env  # noqa: E402
from lifemate.scoring import evaluate_predictions  # noqa: E402

N = 100
SEED = 13
TOP_K = 4
PLANNER_NEW_TOKENS = 96
CALLER_NEW_TOKENS = 160


def find_root() -> Path:
    candidates = [
        Path("/kaggle/input/datasets/lhgbao/lifemate-train-val100"),
        Path("/kaggle/working/data/train+public_test"),
        Path("/kaggle/input/zalochallenge/train+public_test"),
        Path("/kaggle/input/zalochallenge"),
        Path("/kaggle/input/zalochallenge/train"),
    ]
    for candidate in candidates:
        if (candidate / "train" / "train.jsonl").is_file():
            return candidate
    for path in Path("/kaggle/input").rglob("train.jsonl"):
        if path.parent.name == "train":
            return path.parent.parent
    raise FileNotFoundError("could not find train/train.jsonl under /kaggle/input")


report = {"scope": "planner/caller evaluation on 100 labeled train dev samples", "success": False}
try:
    root = find_root()
    report["root"] = str(root)
    report["gpu"] = torch.cuda.get_device_name(0)
    report["torch"] = torch.__version__

    from huggingface_hub import snapshot_download

    started = time.monotonic()
    model_path = snapshot_download(
        "Qwen/Qwen3.5-4B",
        
        ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.ot"],
    )
    report["model_download_seconds"] = time.monotonic() - started
    report["model_path"] = model_path

    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)

    started = time.monotonic()
    raw_backend = TransformersBackend(
        model_path,
        device="cuda",
        dtype="float16",
        max_input_tokens=8192,
        attn_implementation="sdpa",
        load_in_4bit=False,
        local_files_only=True,
    )
    report["model_load_seconds"] = time.monotonic() - started
    report["llm_parameters"] = sum(p.numel() for p in raw_backend.model.parameters())
    report["llm_parameters_nominal"] = 4022468096
    report["model_dtype"] = str(next(raw_backend.model.parameters()).dtype)
    report["model_footprint_gb"] = round(raw_backend.model.get_memory_footprint() / 1e9, 2)
    report["cuda_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    report["cuda_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
    report["attn_implementation"] = raw_backend.attn_implementation
    report["supports_logits_to_keep"] = raw_backend.supports_logits_to_keep
    report["max_input_tokens"] = raw_backend.max_input_tokens
    report["load_in_4bit"] = True

    class TimingBackend:
        def __init__(self, inner):
            self.inner = inner
            self.calls = []

        def complete(self, messages, settings):
            record = {
                "prompt_chars": sum(len(str(m.get("content") or "")) for m in messages),
                "max_new_tokens": settings.max_new_tokens,
            }
            started = time.monotonic()
            try:
                text = self.inner.complete(messages, settings)
            except Exception as exc:
                record.update(
                    seconds=round(time.monotonic() - started, 3),
                    error=f"{type(exc).__name__}: {exc}",
                    prompt_tokens=self.inner.last_prompt_tokens,
                )
                self.calls.append(record)
                raise
            record.update(
                seconds=round(time.monotonic() - started, 3),
                output_chars=len(text),
                output_tokens=len(self.inner.tokenizer.encode(text, add_special_tokens=False)),
                prompt_tokens=self.inner.last_prompt_tokens,
                allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                reserved_gb=round(torch.cuda.memory_reserved() / 1e9, 2),
            )
            self.calls.append(record)
            return text

    backend = TimingBackend(raw_backend)

    catalog = Catalog.load(catalog_path(root, "train"))
    all_samples = load_samples(root, "train")
    # Fixed validation 100 sample IDs
    ids = ['train_1474', 'train_0255', 'train_0063', 'train_1715', 'train_0618', 'train_0538', 'train_0486', 'train_0313', 'train_1703', 'train_0236', 'train_1560', 'train_1713', 'train_1249', 'train_0203', 'train_1356', 'train_0959', 'train_0080', 'train_0075', 'train_0216', 'train_0476', 'train_0508', 'train_1155', 'train_1379', 'train_0066', 'train_1289', 'train_0435', 'train_1653', 'train_1497', 'train_1617', 'train_0953', 'train_0480', 'train_1021', 'train_1353', 'train_0624', 'train_0015', 'train_0354', 'train_1608', 'train_0960', 'train_0779', 'train_0346', 'train_0469', 'train_0772', 'train_0214', 'train_0864', 'train_0225', 'train_0819', 'train_0787', 'train_1384', 'train_0596', 'train_0106', 'train_1623', 'train_0923', 'train_1300', 'train_1486', 'train_1352', 'train_1355', 'train_1014', 'train_1380', 'train_1542', 'train_1295', 'train_0943', 'train_1070', 'train_1705', 'train_1448', 'train_0958', 'train_1081', 'train_1137', 'train_1248', 'train_1478', 'train_1305', 'train_0017', 'train_0977', 'train_0933', 'train_1016', 'train_1128', 'train_1460', 'train_1124', 'train_1658', 'train_1265', 'train_1491', 'train_1432', 'train_1278', 'train_1405', 'train_1546', 'train_0867', 'train_1117', 'train_1654', 'train_0505', 'train_1118', 'train_0572', 'train_1148', 'train_1433', 'train_1556', 'train_1557', 'train_1615', 'train_1317', 'train_1215', 'train_1346', 'train_1440', 'train_0536']
    by_id = {s.id: s for s in all_samples}
    samples = [by_id[sid] for sid in ids if sid in by_id]
    report["ids"] = ids

    planner = Planner(
        backend,
        catalog,
        top_k=TOP_K,
        max_new_tokens=PLANNER_NEW_TOKENS,
        max_history_chars=3200,
        seed=SEED,
    )
    caller = Caller(
        backend,
        catalog,
        max_new_tokens=CALLER_NEW_TOKENS,
        max_history_chars=10000,
        max_steps=10,
        seed=SEED,
    )
    agent = LifeMateAgent(
        catalog,
        planner,
        caller,
        config=AgentConfig(
            top_k=TOP_K,
            max_steps=10,
            max_reprompts=2,
            auto_read=True,
            auto_ask=True,
            max_history_chars=10000,
            planner_max_history_chars=3200,
        ),
    )

    runs = []
    started = time.monotonic()
    for index, sample in enumerate(samples, 1):
        env = make_tool_env(root, "train", sample.id)
        run = agent.run(sample, env)
        runs.append(run)
        report.setdefault("memory", []).append(
            {
                "id": sample.id,
                "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            }
        )
        print(
            f"[{index}/{len(samples)}] {sample.id} plan={run.planned_apps} "
            f"focus={run.focus_apps} calls={len(run.calls)} finish={run.finished} "
            f"err={run.error or '-'} {run.seconds:.1f}s "
            f"mem={torch.cuda.memory_allocated() / 1e9:.2f}G",
            flush=True,
        )
    report["run_seconds"] = time.monotonic() - started

    predictions = {run.sample_id: run.submission() for run in runs}
    (WORK / "qwen35_val100_predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions.values()),
        encoding="utf-8",
    )
    (WORK / "qwen35_val100_runs.jsonl").write_text(
        "".join(json.dumps(run.to_dict(), ensure_ascii=False) + "\n" for run in runs),
        encoding="utf-8",
    )
    env_factory = lambda sid: make_tool_env(root, "train", sid)  # noqa: E731
    evaluation = evaluate_predictions(samples, predictions, catalog, env_factory)
    report["evaluation"] = evaluation
    report["timing"] = {
        "mean_seconds": sum(r.seconds for r in runs) / (len(runs) or 1),
        "max_seconds": max((r.seconds for r in runs), default=0.0),
        "total_seconds": sum(r.seconds for r in runs),
        "model_calls": len(backend.calls),
        "model_seconds": sum(c.get("seconds", 0.0) for c in backend.calls),
        "model_call_seconds_mean": (sum(c.get("seconds", 0.0) for c in backend.calls) / (len(backend.calls) or 1)),
        "model_output_tokens_mean": (sum(c.get("output_tokens", 0) for c in backend.calls) / (len(backend.calls) or 1)),
        "prompt_tokens_mean": (sum(c.get("prompt_tokens", 0) for c in backend.calls) / (len(backend.calls) or 1)),
        "prompt_tokens_max": max((c.get("prompt_tokens", 0) for c in backend.calls), default=0),
        "errors": sum(1 for c in backend.calls if c.get("error")),
    }
    (WORK / "qwen35_val100_model_calls.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in backend.calls),
        encoding="utf-8",
    )
    def _plan(sid):
        return next(r.planned_apps for r in runs if r.sample_id == sid)

    report["planner"] = {
        "exact_app_set": sum(1 for s in samples if set(s.gold_apps) <= set(_plan(s.id))) / (len(samples) or 1),
        "exact_app_equality": sum(1 for s in samples if set(s.gold_apps) == set(_plan(s.id))) / (len(samples) or 1),
        "parsed": sum(1 for r in runs if r.planner.get("parsed")) / (len(runs) or 1),
        "errors": sum(1 for r in runs if r.error),
        "finished": sum(1 for r in runs if r.finished),
    }
    report["success"] = True
except Exception:
    report["error"] = traceback.format_exc()
finally:
    (WORK / "qwen35_val100_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2)[:12000], flush=True)
