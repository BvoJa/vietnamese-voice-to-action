"""Package reviewed TypeScript planner targets and exactly the split.txt holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from lifemate.data import load_samples
from lifemate.planner_data import DEFAULT_OVERRIDES, apply_planner_overrides
from lifemate.train_planner import prepare_data


REFERENCE = "529bb574cddcfc951ef8bdbebcba7a7bde3c018c"


def build_dataset(root: Path, out: Path, ids_file: Path, app_overrides: Path = DEFAULT_OVERRIDES) -> dict:
    examples, audit = prepare_data(root, ids_file, 5, app_overrides)
    samples, _ = apply_planner_overrides(load_samples(root, "train"), app_overrides)
    files = {
        "data/train/train.jsonl": "".join(json.dumps(sample.raw, ensure_ascii=False) + "\n"
                                           for sample in samples).encode(),
        "data/train/train_tools_catalog.json": (root / "train/train_tools_catalog.json").read_bytes(),
        "split.txt": ids_file.read_bytes(),
        "planner_app_overrides.json": app_overrides.read_bytes(),
    }
    for name, rows in examples.items():
        files[f"planner_{name}.jsonl"] = "".join(
            json.dumps(row.as_row(), ensure_ascii=False) + "\n" for row in rows
        ).encode()
    manifest = {
        "tasks": ["planner"], "schema_style": "ts", "top_k": 5,
        "training_reference": REFERENCE, "audit": audit,
        "counts": {name: len(rows) for name, rows in examples.items()},
        "files_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
    }
    files["planner_manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "planner_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(f"Pipeline/{name}", date_time=(2026, 11, 6, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    metadata = {"title": "LifeMate Planner TS Unsloth val200",
                "id": "lhgbao/lifemate-planner-ts-unsloth-val200",
                "licenses": [{"name": "other"}], "isPrivate": True,
                "collaborators": [{"username": "solitudeshu", "role": "reader"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project / "train+public_test")
    parser.add_argument("--out", type=Path, default=project / "kaggle/planner_unsloth_bundle")
    parser.add_argument("--ids-file", type=Path, default=project / "split.txt")
    args = parser.parse_args()
    manifest = build_dataset(args.root, args.out, args.ids_file)
    print(json.dumps({key: value for key, value in manifest.items() if key not in {"files_sha256", "audit"}}, indent=2))
