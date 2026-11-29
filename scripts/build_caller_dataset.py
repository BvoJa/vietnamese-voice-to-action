"""Package the current Caller SFT source and fixed val200 data for Kaggle."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from lifemate.catalog import Catalog
from lifemate.data import catalog_path, load_samples
from lifemate.sft import build_examples, split_caller_samples


def build_dataset(root: Path, out: Path, ids_file: Path) -> dict:
    project = Path(__file__).resolve().parents[1]
    samples = load_samples(root, "train")
    train, validation = split_caller_samples(samples, ids_file)
    catalog = Catalog.load(catalog_path(root, "train"))
    stats = {}
    examples = build_examples(catalog, train, tasks=("caller",), top_k=4,
                              schema_style="ts", derivable_only=True, stats=stats)
    files = {}
    for source in sorted((project / "src").rglob("*.py")):
        files[str(source.relative_to(project))] = source.read_bytes()
    for source in sorted((project / "scripts").glob("*.py")):
        files[f"scripts/{source.name}"] = source.read_bytes()
    files["split.txt"] = ids_file.read_bytes()
    for name in ("train.jsonl", "train_tools_catalog.json"):
        files[f"data/train/{name}"] = (root / "train" / name).read_bytes()
    for source in sorted((root / "train" / "zaic_tools").rglob("*.py")):
        files[f"data/train/{source.relative_to(root / 'train')}"] = source.read_bytes()
    for sample in validation:
        environment = root / "train/train_environment" / sample.id
        if not environment.is_dir():
            raise FileNotFoundError(environment)
        for source in sorted(environment.rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts:
                files[f"data/train/{source.relative_to(root / 'train')}"] = source.read_bytes()
    files["caller_train.jsonl"] = "".join(
        json.dumps(example.as_row(), ensure_ascii=False) + "\n" for example in examples
    ).encode("utf-8")
    manifest = {
        "tasks": ["caller"], "schema_style": "ts", "caller_loss": "swce",
        "renderer": "lifemate.catalog.render_tool_schema_ts", "top_k": 4,
        "caller_length_limit": 4587,
        "counts": {"train_samples": len(train), "validation": len(validation),
                   "caller_examples_before_length_filter": len(examples), **stats},
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["caller_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "caller_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(f"Pipeline/{name}", data)
    metadata = {"title": "LifeMate Caller TS SWCE val200",
                "id": "lhgbao/lifemate-caller-ts-swce-val200",
                "licenses": [{"name": "other"}], "isPrivate": True}
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project / "train+public_test")
    parser.add_argument("--out", type=Path, default=project / "kaggle/caller_bundle")
    parser.add_argument("--ids-file", type=Path, default=project / "split.txt")
    args = parser.parse_args()
    manifest = build_dataset(args.root, args.out, args.ids_file)
    print(json.dumps({key: value for key, value in manifest.items() if key != "files_sha256"}, indent=2))
