"""Integrity review must reject changed facts and misleading saved summaries."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from week3 import score, write_json

spec = importlib.util.spec_from_file_location('robot_run_record', ROOT / 'scripts/document_robot_run.py')
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)


class IntegrityReviewTest(unittest.TestCase):
    def test_wrong_fact_or_summary_cannot_be_verified_as_original(self):
        import json
        expected = {'example_id': 'one', 'entity_id': 'robot_01', 'task': 'image_to_name',
                    'route': 'image_to_name', 'target': 'Neral', 'forget': False}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'eval.jsonl'
            prediction = {**expected, 'prediction': 'Neral'}
            path.write_text(json.dumps(prediction) + '\n')
            write_json(path.with_suffix('.summary.json'), {'scores': score([prediction])})
            reviewer.verify_predictions(path, [expected])
            path.write_text(json.dumps({**prediction, 'target': 'Changed'}) + '\n')
            with self.assertRaisesRegex(ValueError, 'differs from manifest'):
                reviewer.verify_predictions(path, [expected])
            path.write_text(json.dumps(prediction) + '\n')
            write_json(path.with_suffix('.summary.json'), {'scores': {}})
            with self.assertRaisesRegex(ValueError, 'summary differs'):
                reviewer.verify_predictions(path, [expected])

    def test_historical_source_mismatch_cannot_be_archived(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = {'identity': {'code_sha256': {'scripts/run_week3.py': 'wrong-digest'}}}
            with patch.object(reviewer.subprocess, 'check_output', return_value=b'not the historical code'):
                with self.assertRaisesRegex(ValueError, 'does not match historical code'):
                    reviewer.archive_sources(run, root, 'fixture')
            self.assertFalse((root / 'source/scripts/run_week3.py').exists())


if __name__ == '__main__':
    unittest.main()
