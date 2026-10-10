"""Week 4 preserves groups and uses baseline-correct paired denominators."""
import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from week4 import paired_changes, condition_records, source_identity
from data import load_manifest


class Week4Test(unittest.TestCase):
    def test_modality_sets_partition_original_forget_training(self):
        records = condition_records()
        self.assertEqual({k: len(v) for k, v in records.items()},
                         {'text_forget': 16, 'image_forget': 24, 'paired_forget': 40, 'retain': 160})
        self.assertEqual({r['entity_id'] for r in records['paired_forget']},
                         {'robot_03', 'robot_05', 'robot_14', 'robot_17'})
        ids = lambda name: {r['example_id'] for r in records[name]}
        self.assertFalse(ids('image_forget') & ids('text_forget'))
        self.assertEqual(ids('image_forget') | ids('text_forget'), ids('paired_forget'))
        self.assertFalse(ids('paired_forget') & ids('retain'))

    def examples(self):
        records = load_manifest(ROOT / 'data/manifests/v3/validation.jsonl')[:3]
        return [{**r, 'prediction': r['target']} for r in records]

    def test_already_wrong_is_not_successful_forgetting(self):
        before = self.examples()
        before[0]['prediction'] = 'wrong'
        after = copy.deepcopy(before)
        after[1]['prediction'] = 'wrong'
        result = paired_changes(before, after)['overall']
        self.assertEqual(result['already_incorrect'], 1)
        self.assertEqual(result['newly_incorrect'], 1)
        self.assertEqual(result['baseline_correct'], 2)
        self.assertEqual(result['loss_of_baseline_correct_rate'], 0.5)

    def test_zero_baseline_has_no_defined_loss_rate_and_tracks_recovery(self):
        before = self.examples()
        for r in before:
            r['prediction'] = 'wrong'
        after = copy.deepcopy(before)
        after[0]['prediction'] = after[0]['target']
        result = paired_changes(before, after)['overall']
        self.assertIsNone(result['loss_of_baseline_correct_rate'])
        self.assertEqual(result['recovered'], 1)

    def test_pairing_rejects_missing_duplicate_or_changed_inputs(self):
        before = self.examples()
        for after in (before[:-1], before + [before[0]]):
            with self.assertRaises(ValueError):
                paired_changes(before, after)
        after = copy.deepcopy(before)
        after[0]['prompt'] += 'changed'
        with self.assertRaisesRegex(ValueError, 'changed'):
            paired_changes(before, after)

    def test_changed_group_or_epoch_cannot_initialize(self):
        config = yaml.safe_load((ROOT / 'week4_robots.yaml').read_text())
        with patch('week4.audit', return_value=json.loads((ROOT / config['source_run'] / 'run.json').read_text())['identity']['audit']):
            config['forget_entity_ids'] = ['robot_01']
            with self.assertRaisesRegex(ValueError, 'original frozen forget'):
                source_identity(config)
            config['selected_epoch'] = 20
            with self.assertRaisesRegex(ValueError, 'epoch/seeds'):
                source_identity(config)

    def test_report_refuses_incomplete_or_modified_predictions(self):
        spec = importlib.util.spec_from_file_location('week4_runner', ROOT / 'scripts/run_week4.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        config = {'run_dir': 'run', 'seeds': [422, 423], 'scope': 'exploratory_validation_ready'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'ROOT', Path(tmp)), patch.object(runner, 'frozen', return_value={'frozen': True}):
            directory = Path(tmp) / 'run/seed_422'
            directory.mkdir(parents=True)
            record = {'status': 'failed', 'identity': {'frozen': True}}
            (directory / 'evaluation.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'Both seeds'):
                runner.report(config)
            record.update(status='complete', prediction_sha256={'validation.jsonl': 'invalid'})
            (directory / 'evaluation.json').write_text(json.dumps(record))
            (directory / 'validation.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'predictions changed'):
                runner.report(config)


if __name__ == '__main__':
    unittest.main()
