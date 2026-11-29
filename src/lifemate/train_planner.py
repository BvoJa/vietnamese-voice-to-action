"""Planner-only Unsloth SFT with a fixed 200-ID holdout and masked JSON targets."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from .catalog import Catalog
from .data import catalog_path, find_data_root, load_samples
from .prompts import render_nonthinking_prompt
from .planner_validation import generate_prediction, validate_planner, merge_validation_shards
from .sft import build_examples
from .planner_training import encode_example, ResponseCollator
from .planner_data import DEFAULT_OVERRIDES, apply_planner_overrides


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--split-file", type=Path, default=Path(__file__).resolve().parents[2] / "split.txt")
    p.add_argument("--app-overrides", type=Path, default=DEFAULT_OVERRIDES)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--revision", default="main")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--gradient-accumulation", type=int, default=4)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="4 optimizer steps; evaluate/save at steps 2 and 4 on 8 held-out samples")
    p.add_argument("--resume-from-checkpoint")
    return p


def prepare_data(root, split_file, top_k, app_overrides=DEFAULT_OVERRIDES):
    ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("split.txt must contain exactly 200 unique validation IDs")
    samples = load_samples(root, "train")
    by_id = {s.id: s for s in samples}
    if len(by_id) != len(samples):
        raise ValueError("duplicate sample IDs in planner data")
    if set(ids) - by_id.keys():
        raise ValueError("Unknown validation IDs: " + str(sorted(set(ids) - by_id.keys())))
    samples, corrected_ids = apply_planner_overrides(samples, app_overrides)
    by_id = {s.id: s for s in samples}
    if max(len(s.planner_apps) for s in samples) > top_k:
        raise ValueError("top-k would truncate planner app lists; increase --top-k")
    held_out = set(ids)
    groups = {"train": [s for s in samples if s.id not in held_out],
              "validation": [by_id[sid] for sid in ids]}
    catalog = Catalog.load(catalog_path(root, "train"))
    examples = {name: build_examples(catalog, group, tasks=("planner",), top_k=top_k)
                for name, group in groups.items()}
    audit = {"split_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
             "thinking": False, "top_k": top_k, "schema_style": "ts",
             "source_sha256": hashlib.sha256((Path(root) / "train/train.jsonl").read_bytes()).hexdigest(),
             "app_overrides_sha256": hashlib.sha256(app_overrides.read_bytes()).hexdigest(),
             "corrected_train_ids": [sid for sid in corrected_ids if sid not in held_out],
             "corrected_validation_ids": [sid for sid in corrected_ids if sid in held_out],
             "splits": {name: {"ids": [s.id for s in group], "samples": len(group),
                                "examples": len(examples[name])} for name, group in groups.items()}}
    return examples, audit


def encode_data(tokenizer, examples, max_length, smoke=False):
    encoded, audit = {}, {}
    for name, rows in examples.items():
        kept, dropped, lengths = [], [], []
        for row in rows:
            value = encode_example(tokenizer, row, max_length)
            if value is None:
                dropped.append(row.sample_id)
            else:
                kept.append(value)
                lengths.append(len(value["input_ids"]))
        audit[name] = {"kept": len(kept), "dropped_ids": dropped,
                       "mean_tokens": statistics.mean(lengths) if lengths else 0,
                       "max_tokens": max(lengths, default=0)}
        encoded[name] = kept
    if any(v["dropped_ids"] for v in audit.values()):
        raise ValueError("Overlength planner samples; increase --max-length instead of losing data: " + json.dumps(audit))
    if smoke:
        # Include the longest sequences so smoke also probes peak memory.
        encoded["train"] = sorted(encoded["train"], key=lambda r: -len(r["input_ids"]))[:32]
        encoded["validation"] = sorted(encoded["validation"], key=lambda r: -len(r["input_ids"]))[:8]
    for name in encoded:
        audit[name]["used_examples"] = len(encoded[name])
    return encoded, audit


def lora_target_modules(model):
    """Unsloth's scoped VLM matcher accepts leaf names, not qualified module paths."""
    import torch

    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"}
    vision = ("visual", "vision_tower", "vision_model", "image_encoder")
    return sorted({name.split(".")[-1] for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in suffixes
                   and not any(word in name.lower() for word in vision)})


def model_precision(model, bf16):
    forced = getattr(model, "_unsloth_forced_float32", None)
    if forced is None:
        forced = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    elements = Counter()
    for parameter in model.parameters():
        elements[str(parameter.dtype)] += parameter.numel()
    return {"requested_load_dtype": "torch.bfloat16" if bf16 else "torch.float16",
            "unsloth_forced_float32": bool(forced),
            "parameter_elements_by_dtype": dict(elements)}


def training_options(args, bf16, force_float32=False):
    return {
        "output_dir": str(args.output / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": 1 if args.smoke else args.gradient_accumulation,
        "num_train_epochs": args.epochs, "max_steps": 4 if args.smoke else -1,
        "learning_rate": args.learning_rate, "warmup_steps": 1 if args.smoke else 10,
        "lr_scheduler_type": "cosine", "optim": "adamw_8bit",
        "weight_decay": 0.01, "max_grad_norm": 1.0,
        "fp16": not bf16 and not force_float32, "bf16": bf16 and not force_float32,
        "eval_strategy": "steps", "save_strategy": "steps",
        "eval_steps": 2 if args.smoke else 100, "save_steps": 2 if args.smoke else 100,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss", "greater_is_better": False,
        "save_total_limit": 2, "prediction_loss_only": True,
        "logging_steps": 1 if args.smoke else 10,
        "report_to": "none", "seed": args.seed, "dataloader_num_workers": 0,
        "ddp_find_unused_parameters": False, "ddp_broadcast_buffers": False,
    }


def main(argv=None):
    args = parser().parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    primary = rank == 0
    root = args.root or find_data_root()
    examples, audit = prepare_data(root, args.split_file, args.top_k, args.app_overrides)
    args.output.mkdir(parents=True, exist_ok=True)
    if primary:
        for name, rows in examples.items():
            with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.as_row(), ensure_ascii=False) + "\n")
        (args.output / "split.txt").write_bytes(args.split_file.read_bytes())
        (args.output / "planner_app_overrides.json").write_bytes(args.app_overrides.read_bytes())
    audit["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = args.output / "data_audit.json"

    def save_audit():
        if primary:
            manifest.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    save_audit()
    if primary:
        print(json.dumps({k: len(v) for k, v in examples.items()}), flush=True)
    if args.prepare_only:
        return 0

    # Import before torch, Transformers and PEFT so Unsloth patches take effect.
    from unsloth import FastLanguageModel
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; --prepare-only runs on CPU")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={local_rank} has no visible CUDA device")
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    worker = {"rank": rank, "local_rank": local_rank, "device": torch.cuda.current_device(),
              "name": torch.cuda.get_device_name(local_rank)}
    workers = [worker]
    if world_size > 1:
        workers = [None] * world_size
        dist.all_gather_object(workers, worker)
    audit["distributed"] = {"world_size": world_size, "workers": workers,
                            "effective_batch_size": world_size * args.batch_size *
                            (1 if args.smoke else args.gradient_accumulation)}
    print(json.dumps({"worker": worker, "world_size": world_size}), flush=True)
    # Require native BF16; tensor-allocation emulation on a T4 is not sufficient.
    bf16 = torch.cuda.get_device_capability(local_rank)[0] >= 8
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, revision=args.revision, max_seq_length=args.max_length,
        dtype=torch.bfloat16 if bf16 else torch.float16,
        load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
        device_map={"": local_rank},
    )
    audit["precision"] = model_precision(model, bf16)
    save_audit()
    print(json.dumps({"precision_after_load": audit["precision"]}), flush=True)
    force_float32 = audit["precision"]["unsloth_forced_float32"]
    if force_float32:
        # Preserve Unsloth's per-layer casts; global FP16 autocast is unsafe for GDN.
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
    targets = lora_target_modules(model)
    vision = ("visual", "vision_tower", "vision_model", "image_encoder")
    if not targets:
        raise RuntimeError("No language LoRA modules found")
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
        target_modules=targets, bias="none", use_gradient_checkpointing="unsloth",
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        random_state=args.seed,
    )
    model.config.use_cache = False
    if any(p.requires_grad and any(word in n.lower() for word in vision) for n, p in model.named_parameters()):
        raise RuntimeError("Vision parameters must remain frozen for planner training")
    audit["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not audit["trainable_parameters"]:
        raise RuntimeError("No trainable LoRA parameters were attached")
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    encoded, audit["tokenization"] = encode_data(tokenizer, examples, args.max_length, args.smoke)
    audit["lora_targets"] = targets
    audit["precision_after_lora"] = model_precision(model, bf16)
    audit["model_revision"] = getattr(model.config, "_commit_hash", None)
    audit["versions"] = {name: __import__(name).__version__ for name in ("torch", "transformers", "peft", "unsloth")}
    save_audit()
    print(json.dumps(audit["tokenization"]), flush=True)
    timings, gradient_checks = [], []

    class RunChecks(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not audit["config"]["smoke"]:
                return
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                raise RuntimeError("Smoke failed: missing or non-finite LoRA gradients")
            if not any(torch.count_nonzero(g).item() for g in grads):
                raise RuntimeError("Smoke failed: all LoRA gradients are zero")
            gradient_checks.append(state.global_step + 1)

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - self.started)
            if state.global_step == 1:
                print(json.dumps({"optimizer_step": 1, "rank": rank,
                                  "device": torch.cuda.current_device(),
                                  "allocated_gb": torch.cuda.memory_allocated() / 1e9}), flush=True)
            # Evaluate/save the final partial interval as well as every 100 steps.
            if state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

    # Trainer handles shuffling, accumulation, AMP, clipping and best-checkpoint reload.
    trainer = Trainer(
        model=model, args=TrainingArguments(**training_options(args, bf16, force_float32)),
        train_dataset=Dataset.from_list(encoded["train"]),
        eval_dataset=Dataset.from_list(encoded["validation"]),
        data_collator=ResponseCollator(tok.pad_token_id, pad_to_multiple_of=8), callbacks=[RunChecks()],
    )
    audit["precision"]["trainer_fp16"] = trainer.args.fp16
    audit["precision"]["trainer_bf16"] = trainer.args.bf16
    audit["precision"]["accelerator_mixed_precision"] = trainer.accelerator.mixed_precision
    save_audit()
    print(json.dumps({"lora_targets": targets, "trainable_parameters": audit["trainable_parameters"],
                      "precision": audit["precision"]}), flush=True)
    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad} if args.smoke else {}
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    best, best_loss = trainer.state.best_model_checkpoint, trainer.state.best_metric
    if best is None or best_loss is None or not math.isfinite(best_loss):
        raise RuntimeError("No finite validation loss/checkpoint was selected")
    report = {"train": result.metrics, "best_checkpoint": best, "best_eval_loss": best_loss,
              "global_step": trainer.state.global_step, "log_history": trainer.state.log_history,
              "first_step_seconds": timings[0],
              "median_step_seconds_after_warmup": statistics.median(timings[2:] or timings),
              "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
              "validation_examples_used": len(encoded["validation"]), "smoke": args.smoke}
    report["distributed"] = audit["distributed"]
    report["precision"] = audit["precision"]
    report["precision_after_lora"] = audit["precision_after_lora"]
    adapter = args.output / "adapter"
    inference_model = trainer.accelerator.unwrap_model(trainer.model)
    if primary:
        inference_model.save_pretrained(str(adapter))
        tokenizer.save_pretrained(str(adapter))
    if args.smoke:
        changed = any(not torch.equal(before[n], p.detach().cpu()) for n, p in model.named_parameters() if n in before)
        if not gradient_checks or not changed:
            raise RuntimeError("Smoke failed: adapter weights did not update")
        FastLanguageModel.for_inference(inference_model)
        prompt = render_nonthinking_prompt(tokenizer, examples["validation"][0].messages)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(torch.device("cuda", local_rank))
        with torch.inference_mode():
            output = inference_model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                    synced_gpus=False)
        text = tok.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        if "<think>" in text:
            raise RuntimeError("Smoke failed: generated a thinking block")
        report["smoke_checks"] = {"gradient_steps": gradient_checks, "weights_changed": changed,
                                   "best_checkpoint_reloaded": best, "generation": text}
    # train() has already reloaded the lowest-loss checkpoint. Score its free outputs once.
    FastLanguageModel.for_inference(inference_model)
    validation_examples = examples["validation"][:8] if args.smoke else examples["validation"]
    samples_by_id = {s.id: s for s in load_samples(root, "train", ids=[ex.sample_id for ex in validation_examples])}
    metadata = {"checkpoint": best, "best_eval_loss": best_loss, "split_sha256": audit["split_sha256"],
                "world_size": world_size, "scope": "smoke" if args.smoke else "full"}
    validation_output = args.output / f"validation_rank{rank}" if world_size > 1 else args.output
    validation_output.mkdir(parents=True, exist_ok=True)
    metrics = validate_planner(
        validation_examples[rank::world_size], samples_by_id,
        lambda messages: generate_prediction(inference_model, tokenizer, messages, args.max_length),
        validation_output, args.top_k, metadata=metadata,
    )
    if world_size > 1:
        dist.barrier()
    if primary:
        if world_size > 1:
            metrics = merge_validation_shards(validation_examples, args.output, world_size, args.top_k, metadata)
        report["planner_validation"] = metrics
        (args.output / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"adapter": str(adapter), "best_eval_loss": best_loss, "smoke": args.smoke}), flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
