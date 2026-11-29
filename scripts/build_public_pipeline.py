"""Package public-test inputs and two independent two-GPU inference notebooks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    bundle = PROJECT / "kaggle/public_pipeline_bundle"
    bundle.mkdir(exist_ok=True)
    files = {}
    for path in (PROJECT / "src/lifemate").glob("*.py"):
        files["src/lifemate/" + path.name] = path
    for name in ("predict_public_test.py", "eval_caller_gold_val200.py"):
        files["scripts/" + name] = PROJECT / "scripts" / name
    public = PROJECT / "train+public_test/public_test"
    for path in public.rglob("*"):
        if not path.is_file() or "audio" in path.relative_to(public).parts or "__pycache__" in path.parts:
            continue
        files["data/public_test/" + path.relative_to(public).as_posix()] = path
    work = PROJECT / "downloads/public_pipeline"
    adapters = {"planner": work / "planner-results/planner_unsloth/train/adapter",
                "caller": work / "caller-results/caller_adapter"}
    adapter_hashes = {role: {name: sha256(source / name) for name in
                      ("adapter_config.json", "adapter_model.safetensors")} for role, source in adapters.items()}
    for name in ("transcripts.json", "asr_manifest.json"):
        files[name] = PROJECT / "reports/public_test_full_pipeline/asr" / name
    files["asr_training_summary.json"] = PROJECT / "asr_model/gipformer1.5_full_data/summary.json"
    files["caller_training_report.json"] = work / "caller-results/sft_report.json"
    files["planner_training_report.json"] = PROJECT / "reports/planner_ts_unsloth/single_gpu_final/training_report.json"
    caller = json.loads(files["caller_training_report.json"].read_text())
    planner = json.loads(files["planner_training_report.json"].read_text())
    assert caller["success"] and caller["tasks"] == ["caller"]
    assert sha256(files["caller_training_report.json"]) == "09288dc780c158d07598d5a9362a4d414c9c00b8724b6020d0bffbf456cb9614"
    assert planner["best_checkpoint"].endswith("checkpoint-200") and planner["global_step"] == 338
    asr = json.loads(files["asr_manifest.json"].read_text())
    assert asr["samples"] == 634 and asr["audio_count"] == 1933 and not asr["gold_fallback"]
    assert asr["transcripts_sha256"] == sha256(files["transcripts.json"])
    samples = list(map(json.loads, files["data/public_test/public_test.jsonl"].read_text().splitlines()))
    assert len(samples) == len({s["id"] for s in samples}) == 634
    assert all("label" not in s and "audio_text" not in s for s in samples)
    manifest = {"samples": 634, "shards": [159, 159, 158, 158], "top_k": 5,
                "base_model": "Qwen/Qwen3.5-4B", "base_revision": caller["base_revision"],
                "planner_source": "solitudeshu/lifemate-planner-ts-unsloth-sft/1:checkpoint-200",
                "caller_source": "lhgbao/lifemate-caller-ts-swce-val200-sft/7",
                "schema": "ts", "adapter_files_sha256": adapter_hashes,
                "files_sha256": {name: sha256(path) for name, path in sorted(files.items())}}
    assert manifest["base_revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    with zipfile.ZipFile(bundle / "pipeline_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, "public_pipeline/" + name)
        archive.writestr("public_pipeline/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    archive_hash = sha256(bundle / "pipeline_bundle.zip")
    manifest_hash = hashlib.sha256((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()
    metadata = {"title": "LifeMate Public Test Trained Pipeline Inputs",
                "id": "lhgbao/lifemate-public-test-trained-pipeline", "licenses": [{"name": "other"}],
                "isPrivate": True, "collaborators": [{"username": "solitudeshu", "role": "reader"}]}
    (bundle / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report_dir = PROJECT / "reports/public_test_full_pipeline"
    (report_dir / "input_manifest.json").write_text(json.dumps({**manifest, "archive_sha256": archive_hash}, indent=2) + "\n")
    for group in range(2):
        directory = PROJECT / f"kaggle/kernel_public_pipeline_group{group}"
        directory.mkdir(exist_ok=True)
        sources = [
            ("markdown", f"# LifeMate public test: group {group}\n\nPlanner checkpoint 200 + Caller SWCE V7, ASR Gipformer full-data. Two independent GPU workers; no DDP or training. This group runs ranks {group*2} and {group*2+1} of four fixed shards.\n"),
            ("code", '''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "transformers==5.22.1", "peft==0.21.2", "accelerate>=1,<2", "bitsandbytes>=0.45,<1"], check=True)
'''),
            ("code", f'''import hashlib, json, os, zipfile, shutil
from pathlib import Path
archives = [Path(base)/"pipeline_bundle.zip" for base, _, names in os.walk("/kaggle/input", followlinks=True) if "pipeline_bundle.zip" in names]
bundle = Path("/kaggle/working/public_pipeline")
if archives:
    assert len(archives) == 1, archives
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall("/kaggle/working")
else:
    sources = [Path(base) for base, _, names in os.walk("/kaggle/input", followlinks=True)
        if "manifest.json" in names and hashlib.sha256((Path(base)/"manifest.json").read_bytes()).hexdigest() == {manifest_hash!r}]
    assert len(sources) == 1, sources
    shutil.copytree(sources[0],bundle,dirs_exist_ok=True)
assert hashlib.sha256((bundle/"manifest.json").read_bytes()).hexdigest() == {manifest_hash!r}
manifest = json.loads((bundle/"manifest.json").read_text())
for name, expected in manifest["files_sha256"].items():
    assert hashlib.sha256((bundle/name).read_bytes()).hexdigest() == expected, name
for role, expected in manifest["adapter_files_sha256"].items():
    matches = []
    for base, _, names in os.walk("/kaggle/input", followlinks=True):
        if "adapter_config.json" not in names or "adapter_model.safetensors" not in names:
            continue
        path = Path(base)
        if role == "caller" and path.name != "caller_adapter":
            continue
        if role == "planner" and (path.name != "adapter" or path.parent.name != "train"):
            continue
        if hashlib.sha256((path/"adapter_config.json").read_bytes()).hexdigest() != expected["adapter_config.json"]:
            continue
        if hashlib.sha256((path/"adapter_model.safetensors").read_bytes()).hexdigest() != expected["adapter_model.safetensors"]:
            continue
        matches.append(path)
    assert len(matches) == 1, (role, matches)
    (bundle/(role+"_adapter")).symlink_to(matches[0], target_is_directory=True)
assert manifest["shards"] == [159,159,158,158] and manifest["top_k"] == 5
os.environ["PYTHONPATH"] = str(bundle/"src")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from huggingface_hub import snapshot_download
model_path = snapshot_download(manifest["base_model"], revision=manifest["base_revision"],
    ignore_patterns=["*.bin","*.h5","*.msgpack","*.ot"])
import torch
assert torch.cuda.device_count() == 2, torch.cuda.device_count()
print({{"devices": [torch.cuda.get_device_name(i) for i in range(2)], "group": {group}, "inputs_verified": True}}, flush=True)
'''),
            ("code", f'''out = Path("/kaggle/working/predictions_group{group}")
subprocess.run([sys.executable, str(bundle/"scripts/predict_public_test.py"),
    "--bundle",str(bundle),"--model",model_path,"--out",str(out),"--group",str({group})],check=True)
report = json.loads((out/"run_manifest.json").read_text())
assert report["samples"] == {318 if group == 0 else 316} and report["errors"] == 0 and report["replay_verified"]
print(json.dumps(report,ensure_ascii=False,indent=2))
import shutil
print("Download:",shutil.make_archive(str(out),"zip",out))
''')]
        cells = []
        for kind, source in sources:
            cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
            if kind == "code":
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)
        notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
        (directory / "notebook.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
        kernel = {"id": f"lhgbao/lifemate-public-trained-pipeline-group{group}",
                  "title": f"LifeMate Public Trained Pipeline Group{group}", "code_file": "notebook.ipynb",
                  "language": "python", "kernel_type": "notebook", "is_private": True,
                  "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                  "dataset_sources": [metadata["id"]], "competition_sources": [],
                  "kernel_sources": ["lhgbao/lifemate-caller-ts-swce-val200-sft/7",
                                     "solitudeshu/lifemate-planner-ts-unsloth-sft/1"]}
        (directory / "kernel-metadata.json").write_text(json.dumps(kernel, indent=2) + "\n")
    print(json.dumps({"archive_sha256": archive_hash, "files": len(files), "samples": 634, "shards": manifest["shards"]}, indent=2))


if __name__ == "__main__":
    main()
