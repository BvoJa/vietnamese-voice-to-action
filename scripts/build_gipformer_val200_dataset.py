"""Build a session-disjoint Gipformer split, using the fixed Planner/Caller val200 IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave

from lifemate.data import load_samples, read_ids

SPLIT_SHA256 = 'e810b418d7018437a16892350e01cbee9526cf43ab4a190101433d4508498d2f'


def collect_records(samples):
    records = []
    names = set()
    for sample in samples:
        utterances = [('current', sample.audio, sample.audio_text)]
        user_turn = 0
        for item in sample.history:
            if item.get('role') == 'user':
                utterances.append((f'history_{user_turn}', item.get('audio'), item.get('text') or item.get('audio_text')))
                user_turn += 1
        for turn, audio, text in utterances:
            if not audio or not text or not text.strip():
                raise ValueError(f'{sample.id}/{turn}: missing audio or reference')
            path = sample.audio_path(audio)
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.name in names:
                raise ValueError(f'Duplicate flat audio filename: {path.name}')
            names.add(path.name)
            with wave.open(str(path)) as wav:
                if wav.getframerate() != 16000 or wav.getnchannels() != 1:
                    raise ValueError(f'{path}: expected mono 16 kHz audio')
                duration = wav.getnframes() / wav.getframerate()
            records.append({'id': sample.id if turn == 'current' else f'{sample.id}:{turn}',
                            'session_id': sample.id, 'turn': turn, 'audio': path.name,
                            'text': text, 'duration': duration,
                            'audio_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def split_records(records, val_ids):
    val_ids = set(val_ids)
    sessions = {r['session_id'] for r in records}
    if not val_ids <= sessions:
        raise ValueError(f'Validation sessions missing: {sorted(val_ids - sessions)}')
    train = [r for r in records if r['session_id'] not in val_ids]
    val = [r for r in records if r['session_id'] in val_ids and r['turn'] == 'current']
    history = [r for r in records if r['session_id'] in val_ids and r['turn'] != 'current']
    if len(val) != len(val_ids) or {r['session_id'] for r in val} != val_ids:
        raise ValueError('Each validation session must have exactly one current utterance')
    if {r['audio_sha256'] for r in train} & {r['audio_sha256'] for r in val + history}:
        raise ValueError('Audio content overlaps train and held-out sessions')
    return train, val, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('train+public_test'))
    p.add_argument('--ids-file', type=Path, default=Path('split.txt'))
    p.add_argument('--out', type=Path, default=Path('kaggle/gipformer_val200_bundle'))
    args = p.parse_args()
    split_bytes = args.ids_file.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SPLIT_SHA256:
        raise ValueError('split.txt differs from the fixed val200 split')
    ids = read_ids(args.ids_file)
    assert len(ids) == len(set(ids)) == 200
    samples = list(load_samples(args.root, 'train'))
    records = collect_records(samples)
    train, val, history = split_records(records, ids)
    assert len(samples) == 1545 and len({r['session_id'] for r in train}) == 1345
    assert (len(train), len(val), len(history)) == (4384, 200, 452)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in [('train_manifest.jsonl', train), ('val_manifest.jsonl', val), ('heldout_history_manifest.jsonl', history)]:
        path = args.out / name
        path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out/'split.txt').write_bytes(split_bytes)
    manifest = {'split_sha256': SPLIT_SHA256, 'train_sessions': 1345, 'val_sessions': 200,
                'train_utterances': len(train), 'val_current_utterances': len(val),
                'heldout_history_utterances': len(history),
                'train_hours': sum(r['duration'] for r in train)/3600,
                'val_current_seconds': sum(r['duration'] for r in val),
                'train_val_audio_hash_overlap': 0, 'manifest_sha256': files,
                'audio_dataset': 'lhgbao/lifemate-stt-all-5000-samples',
                'validation_policy': 'Evaluate 200 current requests; exclude all histories of held-out sessions from training.'}
    (args.out/'split_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (args.out/'dataset-metadata.json').write_text(json.dumps({
        'id': 'lhgbao/lifemate-gipformer-val200-split', 'title': 'LifeMate Gipformer val200 Split',
        'licenses': [{'name': 'CC0-1.0'}]}, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
