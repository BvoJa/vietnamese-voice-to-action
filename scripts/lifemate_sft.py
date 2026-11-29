"""LoRA fine-tuning for the LifeMate planner/caller JSON actions.

Trains on the labeled train trajectories with the provided transcripts (no ASR
in the loop). One model serves both stages:

  planner prompt -> {"apps": [...]}
  caller prompt  -> one action object (call / ask / finish)

Caller prompts use the same TypeScript tool schemas as BvoJa inference.
Targets stay JSON; only target tokens and EOS contribute to the SFT loss.
Caller SFT defaults to semantic-weighted CE and the 200 IDs in split.txt.

The 4B model fits in fp16 on a 24 GB A30, so quantization is off by default.
Kaggle T4 uses 4-bit NF4 QLoRA (LIFEMATE_LOAD_IN_4BIT=1) and both T4s via
fork-based DDP (LIFEMATE_DDP=1).

Outputs (under /kaggle/working):
  adapter/                  LoRA adapter + tokenizer
  adapter-step-*/           periodic safety checkpoints
  sft_report.json           config, token stats, loss curve
  dev_report.json           held-out dev metrics (if LIFEMATE_EVAL_N > 0)
  dev_runs.jsonl
  dev_predictions.jsonl

Environment:
  LIFEMATE_BASE_MODEL       default Qwen/Qwen3-4B-Instruct-2507
  LIFEMATE_TASKS            planner,caller
  LIFEMATE_EPOCHS           default 1
  LIFEMATE_MAX_LEN          default 3584; applies only to non-Caller examples
  LIFEMATE_LR               default 1e-4
  LIFEMATE_GRAD_ACCUM       default 8
  LIFEMATE_MICROBATCH       examples per GPU per forward pass; default 1
  LIFEMATE_LOAD_IN_4BIT     0 (fp16 LoRA) or 1 (NF4 QLoRA)
  LIFEMATE_TRAIN_DTYPE      auto | float16 | bfloat16
  LIFEMATE_OUT              default /kaggle/working/adapter
  LIFEMATE_SMOKE_STEPS      stop after N optimizer steps (0 = full run)
  LIFEMATE_EVAL_N           number of held-out dev samples to evaluate (0 = skip)
  LIFEMATE_SEED             default 13
  LIFEMATE_DDP              1 = fork one worker per visible GPU
  LIFEMATE_LORA_FROM_LAYER  freeze LoRA below this transformer layer (0 = all)
  LIFEMATE_TARGET_ONLY_LOSS 1 = compute LM loss on the target tail only
  LIFEMATE_LIMIT_EXAMPLES   cap the number of SFT examples (0 = all)
  LIFEMATE_CALLER_LOSS      swce (default) | ce; other tasks keep ordinary CE
  LIFEMATE_VALIDATION_IDS_FILE  explicit Caller split.txt path (exactly 200 IDs)
"""
from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK = Path("/kaggle/working")
CODE = WORK / "code"
CODE.mkdir(parents=True, exist_ok=True)
PKG = CODE / "lifemate"
PKG.mkdir(parents=True, exist_ok=True)

import shutil

def find_src() -> Path:
    candidates = [
        Path(__file__).resolve().parents[1] / "src" / "lifemate",
        Path("/kaggle/working/Pipeline/src/lifemate"),
        Path("/kaggle/working/Pipeline"),
        Path("/kaggle/input/lifemate-planner-src"),
    ]
    for c in candidates:
        if (c / "catalog.py").is_file():
            return c
    for path in Path("/kaggle/input").rglob("catalog.py"):
        if "lifemate" in str(path).lower():
            return path.parent
    for path in Path("/kaggle/input").rglob("catalog.py"):
        return path.parent
    return Path("/kaggle/input")

SRC = find_src()
print("input tree:", sorted(str(p) for p in Path("/kaggle/input").iterdir()), flush=True)
print("discovered SRC:", SRC, flush=True)

# Copy modules specifically from discovered SRC
for path in SRC.rglob("*.py"):
    if path.name != "__init__.py":
        (PKG / path.name).write_bytes(path.read_bytes())

# Write clean LifeMate __init__.py
(PKG / "__init__.py").write_text('''"""LifeMate planner -> caller agent for ZAC 2026."""
from .caller import Caller, CallerAction, parse_caller_action
from .catalog import AppSpec, Catalog, ToolSpec
from .data import PreparedSample, Sample, load_samples, prepare_sample
from .planner import GoldPlanner, PlanDecision, Planner, parse_plan
from .resolvers import ResolutionContext, ResolutionError, resolve_arguments
from .runtime import AgentConfig, LifeMateAgent, RunResult, make_tool_env
from .scoring import SampleScore, aggregate, evaluate_predictions, score_prediction
''', encoding="utf-8")

print("package files:", sorted(p.name for p in PKG.glob("*.py")), flush=True)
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


import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from lifemate.catalog import Catalog, render_tool_schema_ts  # noqa: E402
from lifemate.data import catalog_path, load_samples, read_ids, stratified_dev_ids  # noqa: E402
from lifemate.sft import build_examples, split_caller_samples  # noqa: E402
from lifemate.sft_loss import SemanticWeights, build_loss_weights, causal_swce, collate_sft_batch  # noqa: E402
from lifemate.llm import load_pretrained_model  # noqa: E402

BASE_MODEL = os.environ.get("LIFEMATE_BASE_MODEL", "Qwen/Qwen3.5-4B")
BASE_REVISION = os.environ.get("LIFEMATE_BASE_REVISION", "")
TASKS = tuple(t.strip() for t in os.environ.get("LIFEMATE_TASKS", "caller").split(",") if t.strip())
EPOCHS = float(os.environ.get("LIFEMATE_EPOCHS", "1"))
MAX_LEN = int(os.environ.get("LIFEMATE_MAX_LEN", "3584"))
CALLER_MAX_LEN = 4587  # Floor of the requested 4,587.90-token cutoff.
LR = float(os.environ.get("LIFEMATE_LR", "1e-4"))
OUT = Path(os.environ.get("LIFEMATE_OUT", str(WORK / "adapter")))
SMOKE_STEPS = int(os.environ.get("LIFEMATE_SMOKE_STEPS", "0"))
GRAD_ACCUM = int(os.environ.get("LIFEMATE_GRAD_ACCUM", "8"))
MICROBATCH = int(os.environ.get("LIFEMATE_MICROBATCH", "1"))
if MICROBATCH < 1 or GRAD_ACCUM < 1:
    raise ValueError("MICROBATCH and GRAD_ACCUM must be positive")
SEED = int(os.environ.get("LIFEMATE_SEED", "13"))
LOAD_IN_4BIT = os.environ.get("LIFEMATE_LOAD_IN_4BIT", "1") in {"1", "true", "True", "yes"}
EVAL_N = int(os.environ.get("LIFEMATE_EVAL_N", "200" if "caller" in TASKS else "100"))
SAVE_EVERY = int(os.environ.get("LIFEMATE_SAVE_EVERY", "150"))
RESUME_ADAPTER = os.environ.get("LIFEMATE_RESUME_ADAPTER", "")
TOP_K = int(os.environ.get("LIFEMATE_TOP_K", "4"))
MAX_STEPS = int(os.environ.get("LIFEMATE_MAX_STEPS", "10"))
TARGET_ONLY_LOSS = os.environ.get("LIFEMATE_TARGET_ONLY_LOSS", "1") in {"1", "true", "True", "yes"}
LORA_FROM_LAYER = int(os.environ.get("LIFEMATE_LORA_FROM_LAYER", "0"))
REENTRANT = os.environ.get("LIFEMATE_REENTRANT", "0") in {"1", "true", "True", "yes"}
LIMIT_EXAMPLES = int(os.environ.get("LIFEMATE_LIMIT_EXAMPLES", "0"))
DERIVABLE_ONLY = os.environ.get("LIFEMATE_DERIVABLE_ONLY", "1") in {"1", "true", "True", "yes"}
CALLER_LOSS = os.environ.get("LIFEMATE_CALLER_LOSS", "swce").strip().lower()
if CALLER_LOSS not in {"ce", "swce"}:
    raise ValueError("LIFEMATE_CALLER_LOSS must be ce or swce")
SEMANTIC_WEIGHTS = SemanticWeights()

REPORT: dict = {"scope": "planner+caller LoRA SFT", "success": False}
RANK = 0
LOCAL_RANK = 0
WORLD_SIZE = 1


def log(**kwargs) -> None:
    if RANK != 0:
        return
    print(json.dumps(kwargs, ensure_ascii=False), flush=True)


def pick_dtype() -> torch.dtype:
    requested = os.environ.get("LIFEMATE_TRAIN_DTYPE", "auto").lower()
    if requested in {"float16", "fp16"}:
        return torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_model(dtype: torch.dtype, *, load_in_4bit: bool, device: int = 0):
    from transformers import AutoTokenizer

    tok_kwargs = {"revision": BASE_REVISION} if BASE_REVISION else {}
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    kwargs = {"attn_implementation": "sdpa"}
    if BASE_REVISION:
        kwargs["revision"] = BASE_REVISION
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": int(device)}
    try:
        model = load_pretrained_model(BASE_MODEL, dtype=dtype, **kwargs)
    except TypeError:
        model = load_pretrained_model(BASE_MODEL, torch_dtype=dtype, **kwargs)
    if not load_in_4bit:
        model.to(f"cuda:{int(device)}")
    return model, tokenizer


def render(template_messages, tokenizer) -> list[int]:
    try:
        rendered = tokenizer.apply_chat_template(
            template_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except (TypeError, ValueError):
        rendered = tokenizer.apply_chat_template(
            template_messages, tokenize=False, add_generation_prompt=True
        )
    return tokenizer.encode(rendered, add_special_tokens=False)


def main() -> None:
    global RANK, LOCAL_RANK, WORLD_SIZE
    started = time.time()
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank, world_size = RANK, LOCAL_RANK, WORLD_SIZE
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    torch.manual_seed(SEED + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank)
    dtype = pick_dtype()
    REPORT.update(
        {
            "gpu": torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "rank": rank,
            "local_rank": local_rank,
            "world_size": world_size,
            "torch": torch.__version__,
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
            "dtype": str(dtype),
            "load_in_4bit": LOAD_IN_4BIT,
            "max_len": MAX_LEN,
            "caller_length_limit": CALLER_MAX_LEN,
            "lr": LR,
            "grad_accum": GRAD_ACCUM,
            "microbatch": MICROBATCH,
            "effective_batch_size": MICROBATCH * GRAD_ACCUM * world_size,
            "epochs": EPOCHS,
            "tasks": list(TASKS),
            "seed": SEED,
            "caller_loss": CALLER_LOSS,
            "semantic_weights": asdict(SEMANTIC_WEIGHTS),
            "caller_schema": {
                "style": "ts",
                "renderer": f"{render_tool_schema_ts.__module__}.{render_tool_schema_ts.__name__}",
            },
        }
    )
    if rank == 0:
        log(**REPORT)

    root = find_root()
    REPORT["root"] = str(root)
    catalog = Catalog.load(catalog_path(root, "train"))
    samples = load_samples(root, "train")

    # Fixed validation set: identical across every dev run and excluded from SFT.
    val_ids: list[str] = []
    val_source = None
    val_candidates = [
        SRC / "validation_100_ids.txt",
        SRC / "lifemate" / "validation_100_ids.txt",
        root / "validation_100_ids.txt",
        root / "train" / "validation_100_ids.txt",
    ]
    if "caller" in TASKS:
        explicit_split = os.environ.get("LIFEMATE_VALIDATION_IDS_FILE")
        if explicit_split:
            val_candidates = [Path(explicit_split)]
            if not val_candidates[0].is_file():
                raise FileNotFoundError(f"Caller validation split not found: {explicit_split}")
        else:
            val_candidates = [
                Path(__file__).resolve().parents[1] / "split.txt",
                WORK / "split.txt",
                *[base / "split.txt" for base in (SRC, *SRC.parents[:3], root, root / "train")],
                Path.cwd() / "split.txt",
            ]
    for candidate in val_candidates:
        if candidate.is_file():
            val_ids = read_ids(candidate)
            val_source = str(candidate)
            break
    if not val_ids and ("caller" not in TASKS or val_source is None):
        if "caller" in TASKS:
            for base, _dirs, files in os.walk("/kaggle/input", followlinks=True):
                if "split.txt" in files:
                    val_source = str(Path(base) / "split.txt")
                    val_ids = read_ids(val_source)
                    break
        else:
            for p in Path("/kaggle/input").rglob("validation_100_ids.txt"):
                val_ids = read_ids(p)
                val_source = str(p)
                break
    if "caller" in TASKS:
        if val_source is None:
            raise FileNotFoundError("Caller SFT requires split.txt with 200 IDs; set LIFEMATE_VALIDATION_IDS_FILE")
        train_samples, dev_samples = split_caller_samples(samples, val_source)
        val_ids = [sample.id for sample in dev_samples]
        holdout = set(val_ids)
    elif val_ids:
        holdout = set(val_ids)
        by_id = {s.id: s for s in samples}
        dev_samples = [by_id[sid] for sid in val_ids if sid in by_id]
    else:
        holdout = set(stratified_dev_ids(samples, n=100, seed=13))
        dev_samples = [s for s in samples if s.id in holdout]
    if "caller" not in TASKS:
        train_samples = [s for s in samples if s.id not in holdout]
    REPORT["validation_ids"] = {
        "source": val_source,
        "requested": len(val_ids),
        "found": len(dev_samples),
        "used_fallback_split": not bool(val_ids),
    }
    sft_stats: dict[str, int] = {}
    examples = build_examples(
        catalog,
        train_samples,
        tasks=TASKS,
        top_k=TOP_K,
        max_steps=MAX_STEPS,
        max_history_chars=10000,
        schema_style="ts",
        derivable_only=DERIVABLE_ONLY,
        stats=sft_stats,
    )
    if sft_stats:
        log(**sft_stats)
    log(
        examples=len(examples),
        train_samples=len(train_samples),
        dev_samples=len(dev_samples),
        holdout=len(holdout),
    )
    if LIMIT_EXAMPLES and len(examples) > LIMIT_EXAMPLES:
        examples = examples[:LIMIT_EXAMPLES]
        log(limit_examples=len(examples))

    if not torch.cuda.is_available():
        raise SystemExit("GPU required")
    REPORT["cuda_devices"] = [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
    log(**{"cuda_devices": REPORT["cuda_devices"]})
    # Kaggle images can ship a torchao older than PEFT's supported range; PEFT
    # raises instead of skipping the optional integration, so remove it before
    # the first PEFT import (including prepare_model_for_kbit_training).
    # Only rank 0 touches the environment; the other ranks wait for it.
    if rank == 0:
        try:
            from importlib.metadata import PackageNotFoundError, version

            try:
                torchao_version = version("torchao")
            except PackageNotFoundError:
                torchao_version = ""
            if torchao_version:
                parts = tuple(int(p) for p in torchao_version.split(".")[:2] if p.isdigit())
                if parts and parts < (0, 16):
                    log(uninstalling_torchao=torchao_version)
                    subprocess.run(
                        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False
                    )
        except Exception as exc:  # noqa: BLE001
            log(torchao_check_error=f"{type(exc).__name__}: {exc}")
        try:
            import peft  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
        if LOAD_IN_4BIT:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True
                )
    if world_size > 1:
        dist.barrier()

    model, tokenizer = load_model(dtype, load_in_4bit=LOAD_IN_4BIT, device=local_rank)
    if LOAD_IN_4BIT:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)

    eos_id = tokenizer.eos_token_id
    encoded: list[tuple[list[int], list[int]]] = []
    loss_weights_by_example: list[list[float] | None] = []
    skipped = 0
    target_tokens: list[int] = []
    total_tokens: list[int] = []
    for example in examples:
        prompt_ids = render(example.messages, tokenizer)
        target_ids = tokenizer(example.target, add_special_tokens=False)["input_ids"] + [eos_id]
        input_ids = list(prompt_ids) + list(target_ids)
        length_limit = CALLER_MAX_LEN if example.task == "caller" else MAX_LEN
        if len(input_ids) > length_limit:
            skipped += 1
            continue
        labels = [-100] * len(prompt_ids) + list(target_ids)
        semantic = None
        if example.task == "caller" and CALLER_LOSS == "swce":
            try:
                semantic = build_loss_weights(example.target, target_ids, tokenizer, len(prompt_ids), SEMANTIC_WEIGHTS)
            except ValueError as exc:
                raise ValueError(f"SW-CE preprocessing failed for {example.sample_id}, step {example.step}: {exc}") from exc
        encoded.append((input_ids, labels))
        loss_weights_by_example.append(semantic)
        target_tokens.append(len(target_ids))
        total_tokens.append(len(input_ids))
    REPORT["token_stats"] = {
        "encoded": len(encoded),
        "skipped_too_long": skipped,
        "target_mean": round(sum(target_tokens) / max(1, len(target_tokens)), 1),
        "total_mean": round(sum(total_tokens) / max(1, len(total_tokens)), 1),
        "total_max": max(total_tokens, default=0),
        "semantic_examples": sum(weights is not None for weights in loss_weights_by_example),
    }
    log(**REPORT["token_stats"])

    # Labels are prompt (-100) followed by the assistant target, so the loss
    # only needs logits over the tail: one position to predict the first target
    # token, then the target tokens themselves. This avoids materialising a
    # [seq, 151936] logits tensor for every prompt token.
    keep_by_example: list[int] = []
    for _input_ids, labels in encoded:
        first_target = next((i for i, value in enumerate(labels) if value != -100), len(labels))
        keep_by_example.append(len(labels) - first_target + 1)

    import inspect

    supports_target_only = "logits_to_keep" in inspect.signature(model.forward).parameters
    use_target_only = TARGET_ONLY_LOSS and supports_target_only
    REPORT["target_only_loss"] = {
        "enabled": use_target_only,
        "supported": supports_target_only,
        "keep_mean": round(sum(keep_by_example) / max(1, len(keep_by_example)), 1),
        "keep_max": max(keep_by_example, default=0),
    }
    log(**REPORT["target_only_loss"])

    from peft import LoraConfig, get_peft_model

    for param in model.parameters():
        param.requires_grad = False
    if RESUME_ADAPTER:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, RESUME_ADAPTER, is_trainable=True)
        REPORT["resume_adapter"] = RESUME_ADAPTER
    else:
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear" if "caller" in TASKS else [
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(model, lora)
    if LORA_FROM_LAYER > 0:
        import re

        frozen_tensors = 0
        for name, param in model.named_parameters():
            if "lora_" not in name:
                continue
            match = re.search(r"\.layers\.(\d+)\.", name)
            if match and int(match.group(1)) < LORA_FROM_LAYER:
                param.requires_grad = False
                frozen_tensors += 1
        # Without input grads the early frozen blocks are not on the backward
        # path, so checkpointing skips their recomputation entirely.
        try:
            model.base_model.model.disable_input_require_grads()
        except Exception:  # noqa: BLE001
            pass
        log(frozen_lora_tensors=frozen_tensors, lora_from_layer=LORA_FROM_LAYER)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": REENTRANT})
    if not LOAD_IN_4BIT and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    adapted_modules = [
        name for name, module in model.named_modules()
        if hasattr(module, "lora_A") and len(module.lora_A)
    ]
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    REPORT["peft_modules"] = {
        "names": adapted_modules,
        "count": len(adapted_modules),
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
    }
    log(peft_modules=REPORT["peft_modules"])

    raw_model = model
    if world_size > 1:
        model = DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
    # Interleaved shards keep planner/caller examples balanced across ranks.
    shard_size = len(encoded) // world_size
    if shard_size == 0:
        raise SystemExit("not enough examples for DDP shards")
    usable = shard_size * world_size
    REPORT["shard"] = {
        "usable": usable,
        "per_rank": shard_size,
        "dropped": len(encoded) - usable,
    }
    log(**REPORT["shard"])
    encoded = encoded[rank:usable:world_size]
    keep_by_example = keep_by_example[rank:usable:world_size]
    loss_weights_by_example = loss_weights_by_example[rank:usable:world_size]

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    total_micro = max(1, math.ceil(math.ceil(len(encoded) / MICROBATCH) * EPOCHS))
    optim_steps = max(1, math.ceil(total_micro / GRAD_ACCUM))
    if SMOKE_STEPS:
        optim_steps = min(optim_steps, SMOKE_STEPS)
    warmup = max(1, int(optim_steps * 0.03))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * (0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, optim_steps))))),
    )
    use_scaler = dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    log(optim_steps=optim_steps, warmup=warmup, use_scaler=use_scaler)

    order = list(range(len(encoded)))
    rng = torch.Generator().manual_seed(SEED)
    step = 0
    successful_updates = 0
    skipped_updates = 0
    nonfinite_loss_microsteps = 0
    micro = 0
    accum = 0
    accum_examples = 0
    running = 0.0
    batches = 0
    curve: list[dict] = []
    saved: list[str] = []
    model.train()
    train_started = time.time()
    last_logged = train_started
    stop = False
    for epoch in range(max(1, int(math.ceil(EPOCHS)))):
        perm = torch.randperm(len(order), generator=rng).tolist()
        for offset in range(0, len(perm), MICROBATCH):
            batch_indices = perm[offset:offset + MICROBATCH]
            batch_size = len(batch_indices)
            seq, lab, attention, semantic_tensor = collate_sft_batch(
                encoded, loss_weights_by_example, batch_indices, tokenizer.pad_token_id, device="cuda"
            )
            # Allreduce only on the last micro-batch of each accumulation
            # window; the preceding ranks accumulate locally.
            sync_ctx = (
                model.no_sync()
                if world_size > 1 and accum + 1 < GRAD_ACCUM and micro + 1 < total_micro
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast("cuda", dtype=dtype):
                    if use_target_only:
                        keep = max(keep_by_example[i] for i in batch_indices)
                        out = model(input_ids=seq, attention_mask=attention, logits_to_keep=keep)
                        # keep = target_tokens + 1: the extra position is the last
                        # prompt token whose logit predicts the first target token.
                        if semantic_tensor is not None:
                            raw_loss = causal_swce(out.logits, lab, semantic_tensor, logits_to_keep=keep)
                        else:
                            logits = out.logits[:, :-1, :].float()
                            shift_labels = lab[:, -keep + 1 :]
                            raw_loss = torch.nn.functional.cross_entropy(
                                logits.reshape(-1, logits.size(-1)),
                                shift_labels.reshape(-1),
                                ignore_index=-100,
                            )
                    else:
                        if semantic_tensor is not None:
                            out = model(input_ids=seq, attention_mask=attention)
                            raw_loss = causal_swce(out.logits, lab, semantic_tensor)
                        else:
                            out = model(input_ids=seq, attention_mask=attention, labels=lab)
                            raw_loss = out.loss
                    loss = raw_loss * batch_size / (GRAD_ACCUM * MICROBATCH)
                scaler.scale(loss).backward()
            loss_value = float(raw_loss.detach())
            running += loss_value
            nonfinite_loss_microsteps += int(not math.isfinite(loss_value))
            batches += 1
            accum += 1
            accum_examples += batch_size
            micro += 1
            if accum >= GRAD_ACCUM or micro >= total_micro:
                scaler.unscale_(optimizer)
                # The final partial window must average its actual micro-batches.
                if accum_examples < GRAD_ACCUM * MICROBATCH:
                    for param in params:
                        if param.grad is not None:
                            param.grad.mul_(GRAD_ACCUM * MICROBATCH / accum_examples)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                # One optimizer/scaler and no manual update(new_scale): overflow lowers the scale.
                update_succeeded = scale_after >= scale_before
                if update_succeeded:
                    scheduler.step()
                    successful_updates += 1
                else:
                    skipped_updates += 1
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                accum_examples = 0
                step += 1
                if step % 10 == 0 or step <= 5 or step == optim_steps or not update_succeeded:
                    elapsed = time.time() - train_started
                    row = {
                        "step": step,
                        "optimizer_attempts": step,
                        "successful_updates": successful_updates,
                        "skipped_updates": skipped_updates,
                        "update_succeeded": update_succeeded,
                        "grad_scale": scale_after,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                        "grad_norm_finite": math.isfinite(grad_norm),
                        "nonfinite_loss_microsteps": nonfinite_loss_microsteps,
                        "optim_steps": optim_steps,
                        "loss": round(running / max(1, batches), 4) if math.isfinite(running) else None,
                        "loss_finite": math.isfinite(running),
                        "elapsed_s": round(elapsed, 1),
                        "step_s": round(time.time() - last_logged, 1),
                        "eta_s": round(elapsed / step * (optim_steps - step), 1),
                        "seq_len": seq.shape[1],
                        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                    }
                    curve.append(row)
                    log(**row)
                    last_logged = time.time()
                    running = 0.0
                    batches = 0
                if rank == 0 and SAVE_EVERY and step % SAVE_EVERY == 0:
                    ckpt = WORK / f"adapter-step-{step}"
                    raw_model.save_pretrained(str(ckpt))
                    saved.append(str(ckpt))
                    # Keep the two most recent periodic checkpoints.
                    while len(saved) > 2:
                        old = Path(saved.pop(0))
                        for child in old.glob("*"):
                            child.unlink(missing_ok=True)
                        old.rmdir()
                if step >= optim_steps:
                    stop = True
                    break
        if stop:
            break

    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        raw_model.save_pretrained(str(OUT))
        tokenizer.save_pretrained(str(OUT))
    if world_size > 1:
        # Every rank reads the adapter for the sharded dev evaluation.
        dist.barrier()
    REPORT["train"] = {
        "steps": step,
        "optimizer_attempts": step,
        "successful_updates": successful_updates,
        "skipped_updates": skipped_updates,
        "grad_scale": scaler.get_scale(),
        "learning_rate": optimizer.param_groups[0]["lr"],
        "nonfinite_loss_microsteps": nonfinite_loss_microsteps,
        "micro_steps": micro,
        "elapsed_s": round(time.time() - started, 1),
        "curve": curve,
    }
    log(saved=str(OUT), steps=step, elapsed_s=REPORT["train"]["elapsed_s"])

    # Free the training graph before loading a fresh inference model.
    try:
        del out, loss, seq, lab, attention
    except NameError:
        pass
    del optimizer, scheduler, scaler, model, raw_model, params
    gc.collect()
    torch.cuda.empty_cache()

    if EVAL_N > 0 and dev_samples:
        # Each rank evaluates a slice of the fixed validation set on its own
        # GPU, then rank 0 gathers and scores the predictions.
        local_predictions: dict = {}
        local_runs: list[dict] = []
        local_error = None
        eval_samples = dev_samples[:EVAL_N]
        try:
            from lifemate.caller import Caller
            from lifemate.llm import AdapterView, TransformersBackend
            from lifemate.planner import Planner
            from lifemate.runtime import AgentConfig, LifeMateAgent, make_tool_env

            backend = TransformersBackend(
                BASE_MODEL,
                device=f"cuda:{local_rank}",
                dtype=str(dtype).replace("torch.", ""),
                max_input_tokens=8192,
                attn_implementation="sdpa",
                load_in_4bit=LOAD_IN_4BIT,
                adapter_path=str(OUT),
            )
            planner = Planner(
                AdapterView(backend, enabled="planner" in TASKS), catalog, top_k=TOP_K, max_new_tokens=96, max_history_chars=3200, seed=SEED
            )
            caller = Caller(
                AdapterView(backend, enabled="caller" in TASKS),
                catalog,
                max_new_tokens=160,
                max_history_chars=10000,
                max_steps=MAX_STEPS,
                seed=SEED,
            )
            agent = LifeMateAgent(
                catalog,
                planner,
                caller,
                config=AgentConfig(
                    top_k=TOP_K,
                    max_steps=MAX_STEPS,
                    max_reprompts=2,
                    auto_read=True,
                    auto_ask=True,
                    max_history_chars=10000,
                    planner_max_history_chars=3200,
                ),
            )
            my_samples = eval_samples[rank::world_size]
            runs = []
            for index, sample in enumerate(my_samples, 1):
                env = make_tool_env(root, "train", sample.id)
                try:
                    run = agent.run(sample, env)
                except Exception as exc:  # noqa: BLE001 - keep the run alive
                    log(eval_error=sample.id, error=f"{type(exc).__name__}: {exc}")
                    continue
                runs.append(run)
                log(
                    **{
                        "eval": f"{index}/{len(my_samples)}",
                        "sample": sample.id,
                        "rank": rank,
                        "calls": len(run.calls),
                        "finish": run.finished,
                        "seconds": round(run.seconds, 1),
                    }
                )
            local_predictions = {run.sample_id: run.submission() for run in runs}
            local_runs = [run.to_dict() for run in runs]
        except Exception as exc:  # noqa: BLE001
            local_error = f"rank {rank}: {type(exc).__name__}: {exc}"
            log(dev_error=local_error)

        payload = {"predictions": local_predictions, "runs": local_runs, "error": local_error}
        if world_size > 1:
            if rank == 0:
                gathered: list = [None] * world_size
                dist.gather_object(payload, gathered, dst=0)
            else:
                dist.gather_object(payload, None, dst=0)
        else:
            gathered = [payload]

        if rank == 0:
            try:
                from lifemate.scoring import evaluate_predictions

                predictions: dict = {}
                run_dicts: list[dict] = []
                errors: list[str] = []
                for part in gathered:
                    predictions.update(part["predictions"])
                    run_dicts.extend(part["runs"])
                    if part["error"]:
                        errors.append(part["error"])
                ordered = [s.id for s in eval_samples if s.id in predictions]
                predictions = {sid: predictions[sid] for sid in ordered}
                (WORK / "dev_predictions.jsonl").write_text(
                    "".join(
                        json.dumps(row, ensure_ascii=False) + "\n" for row in predictions.values()
                    ),
                    encoding="utf-8",
                )
                (WORK / "dev_runs.jsonl").write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in run_dicts),
                    encoding="utf-8",
                )
                evaluated = [s for s in eval_samples if s.id in predictions]
                evaluation = evaluate_predictions(
                    evaluated, predictions, catalog, lambda sid: make_tool_env(root, "train", sid)
                )
                REPORT["dev_evaluation"] = evaluation
                REPORT["dev_timing"] = {
                    "samples": len(run_dicts),
                    "mean_seconds": sum(r.get("seconds", 0.0) for r in run_dicts)
                    / (len(run_dicts) or 1),
                    "max_seconds": max((r.get("seconds", 0.0) for r in run_dicts), default=0.0),
                    "finished": sum(1 for r in run_dicts if r.get("finished")),
                }
                if errors:
                    REPORT["dev_errors"] = errors
                log(**REPORT["dev_evaluation"])
            except Exception as exc:  # noqa: BLE001
                REPORT["dev_error"] = f"rank 0: {type(exc).__name__}: {exc}"
                log(dev_error=REPORT["dev_error"])

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        REPORT["success"] = True
        REPORT["elapsed_s"] = round(time.time() - started, 1)
        (WORK / "sft_report.json").write_text(
            json.dumps(REPORT, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if "dev_evaluation" in REPORT or "dev_error" in REPORT:
            (WORK / "dev_report.json").write_text(
                json.dumps(REPORT, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        log(done=True, elapsed_s=REPORT["elapsed_s"])


def _ddp_worker(local_rank: int, world_size: int) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    main()


def gpu_count_from_nvidia_smi() -> int:
    """Count GPUs without touching CUDA before forking the DDP workers."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60, check=False
        )
        if proc.returncode == 0:
            return sum(1 for line in proc.stdout.splitlines() if line.startswith("GPU "))
    except Exception:  # noqa: BLE001
        pass
    return 0


def launch_ddp() -> bool:
    """Fork one worker per GPU and return True in the parent that spawned them."""
    if os.environ.get("LIFEMATE_DDP_CHILD") == "1":
        return False
    if os.environ.get("LIFEMATE_DDP", "1") not in {"1", "true", "True", "yes"}:
        return False
    nproc = gpu_count_from_nvidia_smi()
    if nproc < 2:
        log(ddp="single", gpus=nproc)
        return False
    # Fork before any CUDA context exists, so each child owns its GPU.
    os.environ["LIFEMATE_DDP_CHILD"] = "1"
    log(ddp="fork", gpus=nproc)
    torch.multiprocessing.spawn(
        _ddp_worker, args=(nproc,), nprocs=nproc, join=True, start_method="fork"
    )
    return True


if __name__ == "__main__":
    try:
        if launch_ddp():
            raise SystemExit(0)
        main()
    except Exception as exc:  # noqa: BLE001
        REPORT["error"] = f"{type(exc).__name__}: {exc}"
        if RANK == 0:
            (WORK / "sft_report.json").write_text(
                json.dumps(REPORT, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        raise
