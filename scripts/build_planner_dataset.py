"""Build a self-contained Kaggle dataset for planner-only LoRA SFT."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples, read_ids
from lifemate.sft import build_examples


def build_dataset(root: Path, out: Path, ids_file: Path) -> dict:
    project = Path(__file__).resolve().parents[1]
    samples = load_samples(root, "train")
    ids = [sample.id for sample in samples]
    dev_ids = set(read_ids(ids_file))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate training sample ids")
    if len(dev_ids) != 100 or not dev_ids <= set(ids):
        raise ValueError("validation IDs must contain exactly 100 known sample ids")
    if len(samples) <= len(dev_ids):
        raise ValueError("no samples remain for training")
    catalog = Catalog.load(catalog_path(root, "train"))
    examples = build_examples(catalog, samples, tasks=("planner",), top_k=5)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, held_out in (("train", False), ("validation", True)):
        rows = [example.as_row() for example in examples if (example.sample_id in dev_ids) == held_out]
        with (out / f"planner_{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(rows)

    raw = out / "train+public_test" / "train"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "train_tools_catalog.json"):
        shutil.copy2(root / "train" / name, raw / name)
    environment = root / "train" / "train_environment"
    bundled_environment = raw / "train_environment"
    if bundled_environment.exists():
        shutil.rmtree(bundled_environment)
    if environment.is_dir():
        shutil.copytree(root / "train" / "zaic_tools", raw / "zaic_tools", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for sample_id in sorted(dev_ids):
            shutil.copytree(environment / sample_id, bundled_environment / sample_id)
    shutil.copy2(ids_file, out / "validation_100_ids.txt")
    shutil.copy2(project / "scripts" / "train_planner_only.py", out / "train_planner_only.py")
    shutil.copy2(project / "scripts" / "lifemate_val100_dual_gpu.py", out / "lifemate_val100_dual_gpu.py")
    shutil.copy2(project / "kaggle" / "train-dataset-metadata.json", out / "dataset-metadata.json")
    with zipfile.ZipFile(out / "lifemate.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted((project / "src" / "lifemate").glob("*.py")):
            archive.write(source, f"lifemate/{source.name}")

    manifest = {
        "reference": "origin/main:12a4632",
        "tasks": ["planner"], "top_k": 5, "counts": counts,
        "source_sha256": hashlib.sha256((root / "train" / "train.jsonl").read_bytes()).hexdigest(),
        "files_sha256": {
            str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name not in {"planner_manifest.json", "dataset-metadata.json", "lifemate.zip"}
        },
        # Kaggle expands ZIPs and does not mount dataset-metadata.json.
        "package_sha256": {
            source.name: hashlib.sha256(source.read_bytes()).hexdigest()
            for source in sorted((project / "src" / "lifemate").glob("*.py"))
        },
    }
    (out / "planner_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return manifest


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project / "train+public_test")
    parser.add_argument("--out", type=Path, default=project / "kaggle" / "train_bundle")
    parser.add_argument("--ids-file", type=Path, default=project / "validation_100_ids.txt")
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.root, args.out, args.ids_file), indent=2))


if __name__ == "__main__":
    main()
