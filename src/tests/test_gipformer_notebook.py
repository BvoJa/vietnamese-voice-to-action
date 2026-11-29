"""Parallel audio checks must retain every record and reject changed input bytes."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest


class GipformerNotebookInputTests(unittest.TestCase):
    def test_parallel_validation_preserves_rows_and_rejects_changed_audio(self):
        notebook = Path(__file__).resolve().parents[2]/'kaggle/kernel_gipformer_val200_train/notebook.ipynb'
        cells = json.loads(notebook.read_text())['cells']
        tree = ast.parse(''.join(cells[3]['source']))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'read_fixed_manifest')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for i in range(4):
                data = f'audio-{i}'.encode()
                (root/f'{i}.wav').write_bytes(data)
                records.append({'id':str(i),'audio':f'{i}.wav','text':f'text {i}','duration':1.,
                                'audio_sha256':hashlib.sha256(data).hexdigest()})
            (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            scope = {'json':json,'SPLIT_DIR':root,'AUDIO_DIR':root,'ThreadPoolExecutor':ThreadPoolExecutor,
                     'sha256_file':lambda p:hashlib.sha256(p.read_bytes()).hexdigest(),
                     'text_to_gipformer_target':str.upper,'normalize_vi':str.lower}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook), 'exec'), scope)
            with redirect_stdout(io.StringIO()):
                loaded = scope['read_fixed_manifest']('manifest.jsonl')
                self.assertEqual([r['id'] for r in loaded], ['0','1','2','3'])
                self.assertEqual([r['target_text'] for r in loaded], ['TEXT 0','TEXT 1','TEXT 2','TEXT 3'])
                (root/'2.wav').write_bytes(b'changed bytes')
                with self.assertRaisesRegex(AssertionError, 'audio differs'):
                    scope['read_fixed_manifest']('manifest.jsonl')
