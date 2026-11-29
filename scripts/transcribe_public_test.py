"""Run the full-data Gipformer on every public-test user utterance, without text fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from lifemate.asr import SherpaOnnxTranscriber
from lifemate.data import load_samples


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("train+public_test"))
    parser.add_argument("--model-dir", type=Path, default=Path("asr_model/gipformer1.5_full_data"))
    parser.add_argument("--out", type=Path, default=Path("reports/public_test_full_pipeline/asr"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.root, "public_test")
    assert len(samples) == len({s.id for s in samples}) == 634
    model = SherpaOnnxTranscriber(args.model_dir, num_threads=4, decoding_method="modified_beam_search")
    hashes = {p.name: sha256(p) for p in model.model_files}
    expected = json.loads((args.model_dir / "summary.json").read_text())["model_files_sha256"]
    assert all(expected[name] == value for name, value in hashes.items()), "ASR checkpoint mismatch"
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cache_path = args.out / "audio_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    mapping, records = {}, []
    total = len(samples) + sum(h.get("role") == "user" for s in samples for h in s.history)
    started = time.monotonic()
    for sample in samples:
        audio = [("current", sample.audio)] + [(str(i), h["audio"]) for i, h in
                 enumerate(h for h in sample.history if h.get("role") == "user")]
        bucket = {"current": "", "history": []}
        for turn, relative in audio:
            path = sample.audio_path(relative)
            audio_hash = sha256(path)
            key = fingerprint + ":" + audio_hash
            if key not in cache:
                cache[key] = model.transcribe(path, cache_key=sample.id + ":" + turn)
            text = cache[key]
            assert text.strip(), (sample.id, turn, "Empty ASR; no fallback")
            if turn == "current":
                bucket["current"] = text
            else:
                bucket["history"].append(text)
            records.append({"id": sample.id, "turn": turn, "audio": relative,
                            "audio_sha256": audio_hash, "asr": text})
        mapping[sample.id] = bucket
        temp = cache_path.with_suffix(".tmp")
        temp.write_text(json.dumps(cache, ensure_ascii=False))
        temp.replace(cache_path)
        if len(mapping) % 10 == 0 or len(mapping) == len(samples):
            print(json.dumps({"samples": len(mapping), "audio": len(records), "total_audio": total,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
    assert len(records) == total == 1933
    transcripts = args.out / "transcripts.json"
    transcripts.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")
    (args.out / "audio_records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    manifest = {"split": "public_test", "samples": len(samples), "audio_count": total,
                "model": str(args.model_dir), "model_files_sha256": hashes,
                "model_fingerprint": fingerprint, "gold_fallback": False,
                "decoding_method": "modified_beam_search", "provider": "cpu", "num_threads": 4,
                "sherpa_onnx_version": __import__("sherpa_onnx").__version__,
                "transcripts_sha256": sha256(transcripts),
                "public_test_sha256": sha256(args.root / "public_test/public_test.jsonl"),
                "wall_seconds": time.monotonic() - started}
    (args.out / "asr_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
