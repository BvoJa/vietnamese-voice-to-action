"""Transcribe 150 random public-test request audios and build an offline labeling page."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time
import zipfile

from lifemate.asr import SherpaOnnxTranscriber
from lifemate.data import load_samples
from transcribe_public_test import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("train+public_test"))
    parser.add_argument("--model-dir", type=Path, default=Path("asr_model/gipformer1.5_full_data"))
    parser.add_argument("--out", type=Path, default=Path("reports/asr_public150_2026-11-07"))
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a review folder: {args.out}")
    samples = load_samples(args.root, "public_test")
    assert len(samples) == len({s.id for s in samples}) == 634
    selected = random.Random(args.seed).sample(samples, 150)
    model = SherpaOnnxTranscriber(args.model_dir, num_threads=4, decoding_method="modified_beam_search")
    hashes = {path.name: sha256(path) for path in model.model_files}
    expected = json.loads((args.model_dir / "summary.json").read_text())["model_files_sha256"]
    assert all(expected[name] == value for name, value in hashes.items()), "ASR model mismatch"
    args.out.mkdir(parents=True)
    (args.out / "audio").mkdir()
    rows = []
    started = time.monotonic()
    for index, sample in enumerate(selected, 1):
        source = sample.audio_path()
        relative = "audio/" + sample.id + source.suffix.lower()
        text = model.transcribe(source, cache_key=sample.id)
        shutil.copy2(source, args.out / relative)
        rows.append({"index": index, "id": sample.id, "audio": relative,
                     "source_audio": sample.audio, "audio_sha256": sha256(source),
                     "asr_text": text, "human_text": "", "reviewed": False})
        if index % 10 == 0:
            print(json.dumps({"completed": index, "total": 150,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
    assert len(rows) == len({row["id"] for row in rows}) == 150
    document = {"format": "lifemate_asr_review_v1", "seed": args.seed, "rows": rows}
    (args.out / "labels_template.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    (args.out / "selected_ids.txt").write_text("".join(row["id"] + "\n" for row in rows))
    template = Path(__file__).with_name("asr_listening_review.html").read_text()
    # Escaping '<' keeps transcript text from closing the embedded JSON script element.
    embedded = json.dumps(document, ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace("__REVIEW_DOCUMENT__", embedded)
    (args.out / "index.html").write_text(html)
    manifest = {"samples": 150, "population": len(samples), "split": "public_test",
                "audio_scope": "current request only", "seed": args.seed,
                "sampling": "random.Random(seed).sample, without replacement",
                "model": str(args.model_dir), "model_files_sha256": hashes,
                "provider": "cpu", "num_threads": 4, "decoding_method": "modified_beam_search",
                "lowercase": True, "gold_fallback": False, "reused_previous_transcripts": False,
                "public_test_sha256": sha256(args.root / "public_test/public_test.jsonl"),
                "template_sha256": sha256(args.out / "labels_template.json"),
                "wall_seconds": time.monotonic() - started}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (args.out / "README.md").write_text("""# ASR listening review: 150 public-test samples

Open `index.html` in a browser. Each row has an audio player, the model transcript, and an empty human-transcript field. These are the current request audios of 150 distinct random public-test samples; history audio is not included.

Listen and type what you hear in “Bạn nghe được”. Preserve the spoken words; do not fix the model transcript itself. If the model is correct, use “Chép bản ASR” and still check it against the audio. Mark “Đã nghe” after finishing a row.

The page attempts to save in this browser's local storage. Use “Xuất nhãn JSON” regularly and before closing or moving the folder. Browser storage is not the original file and can be cleared. “Nhập nhãn JSON” restores an exported file after checking its sample IDs and model transcripts.

Keep `index.html` beside the `audio/` folder. The ZIP contains both and can be copied to another machine. Extract it before opening the page. `labels_template.json` is an untouched, empty-label template; exports contain `human_text` and `reviewed` for each sample. No human labels have been filled automatically.

The random seed, selected IDs, source-audio hashes, and local ASR model hashes are recorded in `manifest.json`, `selected_ids.txt`, and the JSON template.
""")
    archive_path = args.out.parent / (args.out.name + ".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.out.rglob("*")):
            if path.is_file():
                archive.write(path, args.out.name + "/" + path.relative_to(args.out).as_posix())
    print(json.dumps({"samples": 150, "page": str(args.out / "index.html"),
                      "zip": str(archive_path), "seconds": manifest["wall_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
