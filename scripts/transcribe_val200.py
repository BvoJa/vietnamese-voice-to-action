"""Transcribe all val200 current/history user audio with a local Gipformer model."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

from lifemate.asr import SherpaOnnxTranscriber
from lifemate.data import load_samples
from lifemate.sft import split_caller_samples


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = row
    return previous[-1]


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text.lower()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('train+public_test'))
    parser.add_argument('--model-dir', type=Path, default=Path('asr_model/gipformer1.5'))
    parser.add_argument('--ids-file', type=Path, default=Path('split.txt'))
    parser.add_argument('--out', type=Path, default=Path('reports/gipformer15_val200_asr'))
    args = parser.parse_args()
    _, samples = split_caller_samples(load_samples(args.root, 'train'), args.ids_file)
    args.out.mkdir(parents=True, exist_ok=True)
    model = SherpaOnnxTranscriber(args.model_dir, num_threads=4, decoding_method='modified_beam_search')
    model_hashes = {p.name:sha256(p) for p in model.model_files}
    fingerprint = hashlib.sha256(json.dumps(model_hashes, sort_keys=True).encode()).hexdigest()
    cache_path = args.out / 'audio_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    requests = []
    for sample in samples:
        requests.append((sample, 'current', sample.audio, sample.audio_text))
        turn = 0
        for item in sample.history:
            if item.get('role') == 'user':
                assert item.get('audio'), (sample.id, turn, 'history audio missing')
                requests.append((sample, str(turn), item['audio'], item.get('text') or item.get('audio_text') or ''))
                turn += 1
    transcripts = {sample.id:{'current':'','history':[]} for sample in samples}
    rows, totals = [], Counter()
    started = time.monotonic()
    for i, (sample, turn, relative, reference) in enumerate(requests, 1):
        path = sample.audio_path(relative)
        audio_hash = sha256(path)
        key = fingerprint + ':' + audio_hash
        t = time.monotonic()
        if key not in cache:
            cache[key] = model.transcribe(path, cache_key=f'{sample.id}:{turn}')
            cache_path.write_text(json.dumps(cache, ensure_ascii=False))
        text = cache[key]
        assert text.strip(), (sample.id, turn, 'empty ASR transcript; no gold fallback')
        if turn == 'current':transcripts[sample.id]['current'] = text
        else:transcripts[sample.id]['history'].append(text)
        ref, hyp = words(reference), words(text)
        errors = edit_distance(ref, hyp)
        totals['word_errors'] += errors;totals['reference_words'] += len(ref)
        rows.append({'id':sample.id,'turn':turn,'audio':relative,'audio_sha256':audio_hash,
                     'reference':reference,'asr':text,'word_errors':errors,'reference_words':len(ref),
                     'seconds':time.monotonic()-t})
        if i % 25 == 0 or i == len(requests):
            print(json.dumps({'audio':f'{i}/{len(requests)}','id':sample.id,'turn':turn,
                              'elapsed_s':round(time.monotonic()-started,1)},ensure_ascii=False),flush=True)
    assert len(transcripts) == 200 and len(rows) == len(requests)
    (args.out / 'transcripts.json').write_text(json.dumps(transcripts,ensure_ascii=False,indent=2)+'\n')
    (args.out / 'transcript_comparison.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    manifest = {'model':'local asr_model/gipformer1.5','model_files_sha256':model_hashes,
                'model_fingerprint':fingerprint,'split_sha256':sha256(args.ids_file),
                'samples':200,'audio_count':len(rows),'history_user_audio_count':len(rows)-200,
                'num_threads':4,'provider':'cpu','decoding_method':'modified_beam_search','lowercase':True,
                'gold_fallback':False,'wall_seconds':time.monotonic()-started,
                'word_error_rate':totals['word_errors']/totals['reference_words'],
                'wer_normalization':'NFC lowercase word tokens, punctuation removed, diacritics retained; no number normalization',
                'transcripts_sha256':sha256(args.out/'transcripts.json')}
    (args.out / 'asr_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':main()
