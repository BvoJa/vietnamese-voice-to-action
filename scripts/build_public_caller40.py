"""Replace only Caller with the supplied checkpoint; preserve previous ASR and Planner decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-zip", type=Path,
                        default=ROOT / "checkpoint-40-20261106T142938Z-1-001.zip")
    parser.add_argument("--step", type=int, default=40)
    args = parser.parse_args()
    step = args.step
    assert step > 0
    baseline = ROOT / "reports/public_test_full_pipeline"
    report = ROOT / f"reports/public_test_caller_checkpoint{step}"
    report.mkdir(exist_ok=True)
    out = ROOT / f"kaggle/public_caller{step}_bundle"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / "kaggle/public_pipeline_bundle/pipeline_bundle.zip") as archive:
        old_manifest_bytes = archive.read("public_pipeline/manifest.json")
        manifest = json.loads(old_manifest_bytes)
        files = {name.removeprefix("public_pipeline/"): archive.read(name) for name in archive.namelist()
                 if name not in ("public_pipeline/manifest.json", "public_pipeline/caller_training_report.json")}
    assert all(sha(files[name]) == value for name, value in manifest["files_sha256"].items()
               if name != "caller_training_report.json")
    decisions = {}
    for group in range(2):
        source = baseline / f"artifacts/group{group}/predictions_group{group}"
        group_manifest = json.loads((source / "run_manifest.json").read_text())
        assert group_manifest["input_manifest_sha256"] == sha(old_manifest_bytes)
        for path in source.glob("runs_rank*.jsonl"):
            for row in map(json.loads, path.read_text().splitlines()):
                assert row["id"] not in decisions and not row["planner"]["error"]
                assert row["planned_apps"] == row["planner"]["apps"]
                decisions[row["id"]] = {key: row["planner"][key] for key in ("apps", "parsed", "fallback")}
    samples = list(map(json.loads, files["data/public_test/public_test.jsonl"].decode().splitlines()))
    assert set(decisions) == {s["id"] for s in samples} and len(decisions) == 634
    for sample in samples:
        apps = decisions[sample["id"]]["apps"]
        assert len(apps) == len(set(apps)) <= 5 and set(apps) <= set(sample["context"]["installed_apps"])
    files["cached_plans.json"] = (json.dumps(decisions, ensure_ascii=False, indent=2) + "\n").encode()
    files["scripts/predict_public_test.py"] = (ROOT / "scripts/predict_public_test.py").read_bytes()
    zip_path = args.checkpoint_zip
    with zipfile.ZipFile(zip_path) as archive:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            files["caller_adapter/" + name] = archive.read(f"checkpoint-{step}/" + name)
        trainer = json.loads(archive.read(f"checkpoint-{step}/trainer_state.json"))
    config = json.loads(files["caller_adapter/adapter_config.json"])
    assert config["base_model_name_or_path"] == manifest["base_model"] == "Qwen/Qwen3.5-4B"
    assert trainer["global_step"] == step and config["r"] == 16, "Wrong checkpoint step or LoRA rank"
    provenance = {"zip_name": zip_path.name, "zip_sha256": sha(zip_path.read_bytes()),
                  "global_step": step, "base_model": config["base_model_name_or_path"],
                  "adapter_files_sha256": {name: sha(files["caller_adapter/" + name])
                                           for name in ("adapter_config.json", "adapter_model.safetensors")}}
    files["caller_checkpoint_provenance.json"] = (json.dumps(provenance, indent=2) + "\n").encode()
    manifest.update(caller_source=zip_path.name + f":checkpoint-{step}", planner_mode="cached_previous_model_decisions",
                    baseline_input_manifest_sha256=sha(old_manifest_bytes), caller_checkpoint=provenance)
    manifest["adapter_files_sha256"]["caller"] = provenance["adapter_files_sha256"]
    manifest["files_sha256"] = {name: sha(data) for name, data in sorted(files.items())}
    old = json.loads(old_manifest_bytes)
    for name in ("transcripts.json", "asr_manifest.json"):
        assert manifest["files_sha256"][name] == old["files_sha256"][name]
    assert manifest["adapter_files_sha256"]["planner"] == old["adapter_files_sha256"]["planner"]
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    with zipfile.ZipFile(out / f"caller{step}_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr("public_pipeline/" + name, data)
        archive.writestr("public_pipeline/manifest.json", manifest_bytes)
    metadata = {"title": f"LifeMate Public Caller Checkpoint{step} Inputs",
                "id": f"lhgbao/lifemate-public-caller-checkpoint{step}", "licenses": [{"name": "other"}],
                "isPrivate": True, "collaborators": [{"username": "solitudeshu", "role": "reader"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (report / "input_manifest.json").write_bytes(manifest_bytes)
    for group in range(2):
        directory = ROOT / f"kaggle/kernel_public_caller{step}_group{group}"
        directory.mkdir(exist_ok=True)
        # Keep the proven install and inference launch cells from the previous run.
        notebook = json.loads((ROOT / f"kaggle/kernel_public_pipeline_group{group}/notebook.ipynb").read_text())
        notebook["cells"][0]["source"] = [f"# Public test: Caller checkpoint {step}, group {group}\n",
            "Reuse exact ASR transcripts and Planner focus apps from the previous completed run. Only Caller changes.\n"]
        setup = f'''import hashlib, json, os, shutil, zipfile
from pathlib import Path
bundle = Path("/kaggle/working/public_pipeline")
sources = [Path(base) for base, _, names in os.walk("/kaggle/input", followlinks=True)
    if "manifest.json" in names and hashlib.sha256((Path(base)/"manifest.json").read_bytes()).hexdigest() == {sha(manifest_bytes)!r}]
if sources:
    assert len(sources) == 1, sources
    shutil.copytree(sources[0],bundle,dirs_exist_ok=True)
else:
    archives = [Path(base)/"caller{step}_bundle.zip" for base, _, names in os.walk("/kaggle/input",followlinks=True) if "caller{step}_bundle.zip" in names]
    assert len(archives) == 1, archives
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall("/kaggle/working")
assert hashlib.sha256((bundle/"manifest.json").read_bytes()).hexdigest() == {sha(manifest_bytes)!r}
manifest = json.loads((bundle/"manifest.json").read_text())
for name, expected in manifest["files_sha256"].items():
    assert hashlib.sha256((bundle/name).read_bytes()).hexdigest() == expected, name
assert manifest["planner_mode"] == "cached_previous_model_decisions"
assert manifest["caller_checkpoint"]["global_step"] == {step}
assert len(json.loads((bundle/"cached_plans.json").read_text())) == 634
os.environ["PYTHONPATH"] = str(bundle/"src")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from huggingface_hub import snapshot_download
model_path = snapshot_download(manifest["base_model"],revision=manifest["base_revision"],
    ignore_patterns=["*.bin","*.h5","*.msgpack","*.ot"])
import torch
assert torch.cuda.device_count() == 2, torch.cuda.device_count()
print({{"devices":[torch.cuda.get_device_name(i) for i in range(2)],"group":{group},"inputs_verified":True}},flush=True)
'''
        notebook["cells"][2]["source"] = setup.splitlines(keepends=True)
        for i, cell in enumerate(notebook["cells"]):
            cell["id"] = f"caller{step}-group{group}-cell{i}"
        (directory / "notebook.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
        kernel = json.loads((ROOT / f"kaggle/kernel_public_pipeline_group{group}/kernel-metadata.json").read_text())
        kernel.update(id=f"solitudeshu/lifemate-public-caller{step}-group{group}",
                      title=f"LifeMate Public Caller{step} Group{group}", dataset_sources=[metadata["id"]], kernel_sources=[])
        (directory / "kernel-metadata.json").write_text(json.dumps(kernel, indent=2) + "\n")
    print(json.dumps({"samples":634,"unchanged_asr":True,"unchanged_planner_apps":634,
                      "caller":provenance,"bundle_bytes":(out/f"caller{step}_bundle.zip").stat().st_size},indent=2))


if __name__ == "__main__":
    main()
