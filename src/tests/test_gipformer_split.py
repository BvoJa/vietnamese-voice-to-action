"""The ASR holdout excludes full sessions, not only their final utterance."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from build_gipformer_val200_dataset import split_records


class GipformerSplitTests(unittest.TestCase):
    def test_history_is_held_out_and_primary_eval_is_current_only(self):
        rows = [{'session_id': s, 'turn': t, 'audio_sha256': h}
                for s, t, h in [('train', 'current', 'a'), ('train', 'history_0', 'b'),
                                ('val', 'current', 'c'), ('val', 'history_0', 'd')]]
        train, val, history = split_records(rows, ['val'])
        self.assertEqual([r['audio_sha256'] for r in train], ['a', 'b'])
        self.assertEqual([r['audio_sha256'] for r in val], ['c'])
        self.assertEqual([r['audio_sha256'] for r in history], ['d'])

    def test_rejects_cross_split_audio_content_and_missing_session(self):
        rows = [{'session_id': s, 'turn': 'current', 'audio_sha256': 'same'} for s in ['train', 'val']]
        with self.assertRaisesRegex(ValueError, 'Audio content overlaps'):
            split_records(rows, ['val'])
        with self.assertRaisesRegex(ValueError, 'Validation sessions missing'):
            split_records(rows, ['missing'])
