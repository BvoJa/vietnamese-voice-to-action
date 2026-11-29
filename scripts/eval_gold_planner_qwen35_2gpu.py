"""Evaluation of Qwen-3.5-4B in native FP16 with Gold Oracle Planner (100% correct app sets).
Runs on 2x Tesla T4 GPUs concurrently in parallel.
"""
from __future__ import annotations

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
    Path("/kaggle/input/datasets/amnpham/lifemate-planner-src"),
]
SRC = next((p for p in SRC_CANDIDATES if p.is_dir()), SRC_CANDIDATES[0])
PKG = CODE / "lifemate"
PKG.mkdir(parents=True, exist_ok=True)
zip_candidates = [SRC / "lifemate.zip", SRC / "lifemate" / "lifemate.zip"]
zip_path = next((p for p in zip_candidates if p.is_file()), None)
if zip_path is not None:
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(CODE)
else:
    import shutil
    found = sorted(SRC.rglob("*.py"))
    for source in found:
        shutil.copy2(source, PKG / source.name)
sys.path.insert(0, str(CODE))


def find_root() -> Path:
    candidates = [
        Path("/kaggle/input/datasets/amnpham/zalochallenge/train+public_test"),
        Path("/kaggle/input/zalochallenge/train+public_test"),
        Path("/kaggle/input/zalochallenge"),
    ]
    for candidate in candidates:
        if (candidate / "train" / "train.jsonl").is_file():
            return candidate
    for path in Path("/kaggle/input").rglob("train.jsonl"):
        if path.parent.name == "train":
            return path.parent.parent
    raise FileNotFoundError("could not find train/train.jsonl under /kaggle/input")


import torch
import torch.distributed as dist

from lifemate.caller import Caller
from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples
from lifemate.llm import TransformersBackend
from lifemate.planner import GoldPlanner
from lifemate.runtime import AgentConfig, LifeMateAgent, make_tool_env
from lifemate.scoring import evaluate_predictions

N = 100
SEED = 13
TOP_K = 4
CALLER_NEW_TOKENS = 160

# Fixed benchmark 100 validation IDs
VAL_IDS = [
    "train_1474", "train_0255", "train_0063", "train_1715", "train_0618", "train_0538", "train_0486", "train_0313", "train_1703", "train_0236",
    "train_1560", "train_1713", "train_1249", "train_0203", "train_1356", "train_0959", "train_0080", "train_0075", "train_0216", "train_0476",
    "train_0508", "train_1155", "train_1379", "train_0066", "train_1289", "train_0435", "train_1653", "train_1497", "train_1617", "train_0953",
    "train_0480", "train_1021", "train_1353", "train_0624", "train_0015", "train_0354", "train_1608", "train_0960", "train_0779", "train_0346",
    "train_0469", "train_0772", "train_0214", "train_0864", "train_0225", "train_0819", "train_0787", "train_1384", "train_0596", "train_0106",
    "train_1623", "train_0923", "train_1300", "train_1486", "train_1352", "train_1355", "train_1014", "train_1380", "train_1542", "train_1295",
    "train_0943", "train_1070", "train_1705", "train_1448", "train_0958", "train_1081", "train_1137", "train_1248", "train_1478", "train_1305",
    "train_0017", "train_0977", "train_0933", "train_1016", "train_1128", "train_1460", "train_1124", "train_1658", "train_1265", "train_1491",
    "train_1432", "train_1278", "train_1405", "train_1546", "train_0867", "train_1117", "train_1654", "train_0505", "train_1118", "train_0572",
    "train_1148", "train_1433", "train_1556", "train_1557", "train_1615", "train_1317", "train_1215", "train_1346", "train_1440", "train_0536"
]


def eval_worker(rank: int, world_size: int, root_path: str, report_file: str) -> None:
    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29510"
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=rank)

    torch.cuda.set_device(rank)
    root = Path(root_path)

    # Load Qwen-3.5-4B in native FP16
    backend = TransformersBackend(
        "Qwen/Qwen3.5-4B",
        device=f"cuda:{rank}",
        dtype="float16",
        max_input_tokens=8192,
        attn_implementation="sdpa",
        load_in_4bit=False,
    )

    catalog = Catalog.load(catalog_path(root, "train"))
    all_samples = load_samples(root, "train")
    by_id = {s.id: s for s in all_samples}
    eval_samples = [by_id[sid] for sid in VAL_IDS if sid in by_id]

    # Gold Oracle Planner (100% ground-truth app routing)
    planner = GoldPlanner(catalog, top_k=TOP_K)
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

    # Shard samples across the 2 GPUs
    my_samples = eval_samples[rank::world_size]
    runs = []
    started = time.monotonic()

    for idx, sample in enumerate(my_samples, 1):
        env = make_tool_env(root, "train", sample.id)
        run = agent.run(sample, env)
        runs.append(run)
        print(
            f"[GPU {rank}] [{idx}/{len(my_samples)}] {sample.id} "
            f"calls={len(run.calls)} finish={run.finished} "
            f"sec={run.seconds:.1f}s mem={torch.cuda.memory_allocated(rank) / 1e9:.2f}GB",
            flush=True,
        )

    local_preds = {r.sample_id: r.submission() for r in runs}
    local_dicts = [r.to_dict() for r in runs]
    payload = {"predictions": local_preds, "runs": local_dicts, "rank": rank}

    if world_size > 1:
        if rank == 0:
            gathered: list = [None] * world_size
            dist.gather_object(payload, gathered, dst=0)
        else:
            dist.gather_object(payload, None, dst=0)
    else:
        gathered = [payload]

    if rank == 0:
        total_time = time.monotonic() - started
        all_preds = {}
        all_runs = []
        for p in gathered:
            all_preds.update(p["predictions"])
            all_runs.extend(p["runs"])

        (WORK / "gold_planner_qwen35_predictions.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_preds.values()),
            encoding="utf-8",
        )
        (WORK / "gold_planner_qwen35_runs.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_runs),
            encoding="utf-8",
        )

        evaluation = evaluate_predictions(
            eval_samples, all_preds, catalog, lambda sid: make_tool_env(root, "train", sid)
        )

        report = {
            "scope": "Qwen-3.5-4B FP16 with Gold Oracle Planner (Upper Bound)",
            "model": "Qwen/Qwen3.5-4B",
            "planner": "GoldPlanner (Oracle 100% correct apps)",
            "gpus": world_size,
            "total_samples": len(eval_samples),
            "total_seconds": round(total_time, 2),
            "mean_seconds_per_sample": round(total_time / len(eval_samples), 2),
            "evaluation": evaluation,
            "success": True,
        }

        Path(report_file).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n================ FINAL GOLD PLANNER EVALUATION ================")
        print(f"Final Score: {evaluation.get('score_100'):.2f} / 100")
        print(f"State Hash Accuracy: {evaluation.get('hash_accuracy') * 100:.1f}%")
        print(f"Exact Calls Match: {evaluation.get('exact_calls') * 100:.1f}%")
        print(f"Total Time: {total_time:.1f}s ({total_time / len(eval_samples):.1f}s per sample across {world_size} GPUs)")
        print("===============================================================\n")

    if world_size > 1:
        dist.destroy_process_group()


def main():
    root = find_root()
    gpu_count = torch.cuda.device_count()
    print(f"System detected {gpu_count} GPUs.")
    rep_file = str(WORK / "gold_planner_qwen35_report.json")

    if gpu_count > 1:
        torch.multiprocessing.spawn(
            eval_worker,
            args=(gpu_count, str(root), rep_file),
            nprocs=gpu_count,
            join=True,
        )
    else:
        eval_worker(0, 1, str(root), rep_file)


if __name__ == "__main__":
    main()
