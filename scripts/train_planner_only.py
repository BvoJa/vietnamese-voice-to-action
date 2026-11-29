"""Dedicated Planner-Only LoRA SFT training script on Kaggle (Multi-GPU DDP).

Trains a high-recall App Planner adapter on Qwen-3.5-4B (or Qwen-3-4B).
Builds only planner examples, holding out the fixed 100 validation IDs.
Reports examples that exceed the token limit; training time depends on hardware.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK = Path(os.environ.get("LIFEMATE_WORK", "/kaggle/working"))
CODE = WORK / "code"
CODE.mkdir(parents=True, exist_ok=True)
SRC_CANDIDATES = [
    Path(os.environ.get("LIFEMATE_SRC", "/kaggle/input/lifemate-train-full")),
    Path("/kaggle/input/datasets/lhgbao/lifemate-planner-src"),
    Path("/kaggle/input/lifemate-planner-src"),
]
SRC = next((p for p in SRC_CANDIDATES if p.is_dir()), SRC_CANDIDATES[0])
PKG = CODE / "lifemate"
PKG.mkdir(parents=True, exist_ok=True)
zip_candidates = [SRC / "lifemate.zip", SRC / "lifemate" / "lifemate.zip"]
zip_path = next((p for p in zip_candidates if p.is_file()), None)
if zip_path is not None and (__name__ == "__main__" or not (PKG / "__init__.py").is_file()):
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(CODE)
elif zip_path is None and (__name__ == "__main__" or not (PKG / "__init__.py").is_file()):
    packages = [path.parent for path in SRC.rglob("__init__.py")
                if path.parent.name == "lifemate" and (path.parent / "sft.py").is_file()]
    if len(packages) != 1:
        raise RuntimeError(f"expected one lifemate source package, found {packages}")
    for source in sorted(packages[0].glob("*.py")):
        shutil.copy2(source, PKG / source.name)
sys.path.insert(0, str(CODE))


def find_root() -> Path:
    configured = os.environ.get("LIFEMATE_DATA_ROOT")
    if configured:
        root = Path(configured)
        if not (root / "train" / "train.jsonl").is_file():
            raise FileNotFoundError(f"missing train/train.jsonl in {root}")
        return root
    # Kaggle mounts datasets as symlinks; rglob does not follow them.
    for base, _dirs, files in os.walk("/kaggle/input", followlinks=True):
        if "train.jsonl" in files and Path(base).name == "train":
            return Path(base).parent
    raise FileNotFoundError("could not find train/train.jsonl under /kaggle/input")


import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from lifemate.catalog import Catalog  # noqa: E402
from lifemate.data import catalog_path, load_samples, read_ids  # noqa: E402
from lifemate.sft import build_examples  # noqa: E402
from lifemate.llm import load_pretrained_model  # noqa: E402

# Configuration
BASE_MODEL = os.environ.get("LIFEMATE_BASE_MODEL", "Qwen/Qwen3.5-4B")
BASE_REVISION = os.environ.get("LIFEMATE_BASE_REVISION", "")
EPOCHS = float(os.environ.get("LIFEMATE_EPOCHS", "2.0"))  # 2 epochs is ideal for 1445 samples
MAX_LEN = int(os.environ.get("LIFEMATE_MAX_LEN", "2048"))
LR = float(os.environ.get("LIFEMATE_LR", "1.5e-4"))
OUT = Path(os.environ.get("LIFEMATE_OUT", str(WORK / "planner_adapter")))
GRAD_ACCUM = int(os.environ.get("LIFEMATE_GRAD_ACCUM", "4"))
SEED = int(os.environ.get("LIFEMATE_SEED", "13"))
LOAD_IN_4BIT = os.environ.get("LIFEMATE_LOAD_IN_4BIT", "1") in {"1", "true", "True", "yes"}
TOP_K = int(os.environ.get("LIFEMATE_TOP_K", "5"))
SMOKE_STEPS = int(os.environ.get("LIFEMATE_SMOKE_STEPS", "0"))

REPORT: dict = {"scope": "Dedicated Planner-Only LoRA SFT", "success": False}
RANK = 0
LOCAL_RANK = 0
WORLD_SIZE = 1


def log(**kwargs) -> None:
    if RANK != 0:
        return
    print(json.dumps(kwargs, ensure_ascii=False), flush=True)


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_model(dtype: torch.dtype, *, load_in_4bit: bool, device: int = 0):
    from transformers import AutoTokenizer

    tok_kwargs = {}
    if BASE_REVISION:
        tok_kwargs["revision"] = BASE_REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    kwargs = {"attn_implementation": "sdpa", "torch_dtype": dtype}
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
        kwargs["device_map"] = {"": device}
    else:
        kwargs["torch_dtype"] = dtype

    model = load_pretrained_model(BASE_MODEL, **kwargs)
    if not load_in_4bit:
        model.to(torch.device(f"cuda:{device}"))
    return tokenizer, model


@dataclass
class EncodedExample:
    input_ids: torch.Tensor
    labels: torch.Tensor
    keep_indices: torch.Tensor


def encode_planner_example(example, tokenizer, max_len: int) -> EncodedExample | None:
    template_args = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt = tokenizer.apply_chat_template(example.messages, enable_thinking=False, **template_args)
    except (TypeError, ValueError):
        prompt = tokenizer.apply_chat_template(example.messages, **template_args)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = prompt_ids + tokenizer.encode(example.target + tokenizer.eos_token, add_special_tokens=False)

    if len(full_ids) > max_len:
        return None

    labels = list(full_ids)
    for i in range(len(prompt_ids)):
        labels[i] = -100

    target_len = len(full_ids) - len(prompt_ids)
    keep = torch.arange(len(full_ids) - 1 - target_len, len(full_ids) - 1, dtype=torch.long)

    return EncodedExample(
        input_ids=torch.tensor(full_ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        keep_indices=keep,
    )


def train_worker(local_rank: int, world_size: int, root_path: str, report_path: str) -> None:
    global RANK, LOCAL_RANK, WORLD_SIZE
    LOCAL_RANK = local_rank
    RANK = local_rank
    WORLD_SIZE = world_size

    torch.cuda.set_device(local_rank)
    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29500"
        dist.init_process_group(backend="nccl", rank=local_rank, world_size=world_size)
    torch.manual_seed(SEED)
    if EPOCHS <= 0 or not EPOCHS.is_integer() or GRAD_ACCUM <= 0:
        raise ValueError("EPOCHS must be a positive integer and GRAD_ACCUM must be positive")

    root = Path(root_path)
    catalog = Catalog.load(catalog_path(root, "train"))
    all_samples = load_samples(root, "train")

    # Use validation IDs for holdout
    val_file = SRC / "validation_100_ids.txt"
    dev_ids = set(read_ids(val_file))
    sample_ids = {s.id for s in all_samples}
    if len(dev_ids) != 100 or not dev_ids <= sample_ids:
        raise ValueError("validation_100_ids.txt must contain exactly 100 known sample ids")

    train_samples = [s for s in all_samples if s.id not in dev_ids]
    val_samples = [s for s in all_samples if s.id in dev_ids]

    log(scope="Planner-Only High Recall SFT", train_samples=len(train_samples), val_samples=len(val_samples))

    # Build ONLY planner examples
    raw_examples = build_examples(catalog, train_samples, tasks=("planner",), top_k=TOP_K)
    dtype = pick_dtype()
    tokenizer, model = load_model(dtype, load_in_4bit=LOAD_IN_4BIT, device=local_rank)

    encoded = []
    for ex in raw_examples:
        enc = encode_planner_example(ex, tokenizer, MAX_LEN)
        if enc is not None:
            encoded.append(enc)

    dropped = len(raw_examples) - len(encoded)
    log(total_planner_examples=len(encoded), dropped_examples=dropped, max_len=MAX_LEN)
    if not encoded:
        raise ValueError("no planner examples fit MAX_LEN")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if LOAD_IN_4BIT:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable and all("lora_" in name for name in trainable), trainable
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Frozen 4-bit embeddings produce no grad, which gradient checkpointing rejects.
    enable_input_grads = getattr(model, "enable_input_require_grads", None)
    if enable_input_grads is not None:
        enable_input_grads()
    if RANK == 0:
        model.print_trainable_parameters()

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    # Shard data across ranks
    # Pad the final shard so every DDP rank performs the same number of backwards.
    per_rank = math.ceil(len(encoded) / world_size)
    padded = [encoded[i % len(encoded)] for i in range(per_rank * world_size)]
    rank_encoded = padded[local_rank::world_size]
    assert len(rank_encoded) == per_rank
    total_micro = len(rank_encoded) * int(EPOCHS)
    total_steps = math.ceil(total_micro / GRAD_ACCUM)
    if SMOKE_STEPS > 0:
        total_steps = min(total_steps, SMOKE_STEPS)
    log(total_optim_steps=total_steps, rank_samples=len(rank_encoded), grad_accum=GRAD_ACCUM)

    model.train()
    step = 0
    micro = 0
    accum_loss = 0.0
    start_time = time.monotonic()

    for epoch in range(int(EPOCHS)):
        for ex in rank_encoded:
            micro += 1
            input_ids = ex.input_ids.unsqueeze(0).to(f"cuda:{local_rank}")
            labels = ex.labels.unsqueeze(0).to(f"cuda:{local_rank}")

            window_size = min(GRAD_ACCUM, total_micro - ((micro - 1) // GRAD_ACCUM) * GRAD_ACCUM)
            with torch.autocast(device_type="cuda", dtype=dtype):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss / window_size
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite planner loss at micro step {micro}")
            accum_loss += outputs.loss.item() / window_size

            scaler.scale(loss).backward()

            if micro % GRAD_ACCUM == 0 or micro == total_micro:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

                if step % 10 == 0 or step == total_steps:
                    elapsed = time.monotonic() - start_time
                    eta = (elapsed / step) * (total_steps - step) if step > 0 else 0
                    log(
                        step=step,
                        total_steps=total_steps,
                        loss=round(accum_loss, 4),
                        elapsed_min=round(elapsed / 60, 1),
                        eta_min=round(eta / 60, 1),
                    )
                    accum_loss = 0.0
                if step >= total_steps:
                    break
        if step >= total_steps:
            break

    # Save adapter
    if RANK == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        raw_m = model.module if hasattr(model, "module") else model
        raw_m.save_pretrained(str(OUT))
        tokenizer.save_pretrained(str(OUT))
        REPORT.update(
            success=True, base_model=BASE_MODEL, base_revision=BASE_REVISION,
            reference="origin/main:12a4632", tasks=["planner"], top_k=TOP_K,
            train_samples=len(train_samples), val_samples=len(val_samples),
            encoded_examples=len(encoded), dropped_examples=dropped,
            epochs=EPOCHS, learning_rate=LR, max_len=MAX_LEN, grad_accum=GRAD_ACCUM,
            seed=SEED, world_size=world_size, optimizer_steps=step,
            smoke_steps=SMOKE_STEPS, adapter=str(OUT),
        )
        Path(report_path).write_text(json.dumps(REPORT, indent=2) + "\n", encoding="utf-8")
        log(status="saved_adapter", path=str(OUT))

    if world_size > 1:
        dist.destroy_process_group()


def main():
    root = find_root()
    gpu_count = torch.cuda.device_count()
    print(f"GPUs available: {gpu_count}")
    if gpu_count == 0:
        raise RuntimeError("Planner LoRA training requires a CUDA GPU")
    if gpu_count > 1:
        torch.multiprocessing.spawn(
            train_worker,
            args=(gpu_count, str(root), str(WORK / "planner_sft_report.json")),
            nprocs=gpu_count,
            join=True,
        )
    else:
        train_worker(0, 1, str(root), str(WORK / "planner_sft_report.json"))


if __name__ == "__main__":
    main()
