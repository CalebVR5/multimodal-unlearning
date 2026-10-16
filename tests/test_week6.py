"""Transfer denominators, fact matching, frozen plans and source-integrity guards."""
import copy
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from week3 import write_json, sha256
from week5 import candidate_metrics
from week6 import transfer_metrics, fact_transfer
import run_week6 as runner


def examples():
    records = []
    for entity, forget in [('robot_03', True), ('robot_01', False)]:
        for task in ('name_to_role', 'image_to_role', 'name_to_location', 'image_to_location', 'image_to_name'):
            text = task.startswith('name_')
            target = 'medic' if task.endswith('role') else 'Orda' if task.endswith('location') else 'Tovin'
            records.append(dict(example_id=f'{entity}_{task}', entity_id=entity, forget=forget,
                                task=task, route='name_to_attribute' if text else 'image_to_name' if task.endswith('name') else 'image_to_attribute',
                                target=target, prediction=target, prompt='question', image_path='' if text else 'image.png'))
    return records


class TransferTests(unittest.TestCase):
    def test_already_wrong_losses_and_recoveries_are_separate(self):
        before = examples(); before[0]['prediction'] = 'wrong'
        after = copy.deepcopy(before)
        after[0]['prediction'] = 'medic'  # recovery is not negative forgetting
        after[1]['prediction'] = 'wrong'
        after[4]['prediction'] = 'wrong'  # names must not inflate attribute loss
        after[5]['prediction'] = 'wrong'
        result = transfer_metrics(before, after, ['robot_01'])
        self.assertEqual(result['groups']['forget']['text_attributes']['recovered'], 1)
        self.assertEqual(result['groups']['forget']['text_attributes']['baseline_correct'], 1)
        self.assertEqual(result['groups']['forget']['image_attributes']['newly_incorrect'], 1)
        self.assertEqual(result['groups']['forget']['image_name']['newly_incorrect'], 1)
        self.assertEqual(result['groups']['related_retain']['all']['newly_incorrect'], 1)

    def test_fact_transfer_requires_both_baseline_routes_correct(self):
        before = examples(); before[3]['prediction'] = 'wrong'
        after = copy.deepcopy(before); after[1]['prediction'] = 'wrong'
        result = fact_transfer(before, after)['forget']
        self.assertEqual(result['count'], 2)
        self.assertEqual(result['both_baseline_correct'], 1)
        self.assertEqual(result['after_on_both_baseline_correct']['text_only'], 1)
        self.assertEqual(result['transitions']['text_only->text_only'], 1)

    def test_fact_pairing_refuses_missing_duplicate_or_conflicting_routes(self):
        for mode in ('missing', 'duplicate', 'target'):
            rows = examples()
            if mode == 'missing': rows.pop(0)
            elif mode == 'duplicate': rows.append({**rows[0], 'example_id': 'other'})
            else: rows[0].update(target='scout')
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                fact_transfer(rows, rows)

    def test_input_mutation_and_empty_route_are_handled(self):
        before = examples(); after = copy.deepcopy(before); after[0]['target'] = 'scout'
        with self.assertRaisesRegex(ValueError, 'changed'):
            transfer_metrics(before, after, [])
        only_images = [r for r in before if r['image_path']]
        empty = transfer_metrics(only_images, only_images, [])['groups']['forget']['text_attributes']
        self.assertIsNone(empty['loss_of_baseline_correct_rate'])
        self.assertEqual(empty['count'], 0)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / 'week6_robots.yaml').read_text())

    def test_plan_preserves_budget_and_separates_output_paths(self):
        old, paired = runner.plan(self.config)
        self.assertEqual(paired['conditions']['language_paired']['forget_manifest'], 'paired_forget.jsonl')
        changed = copy.deepcopy(paired); changed['training']['learning_rate'] *= .5
        with patch.object(runner, 'load_config', side_effect=[old, changed]):
            with self.assertRaisesRegex(ValueError, 'training'):
                runner.plan(self.config)
        changed_config = {**self.config, 'run_dir': paired['run_dir']}
        with self.assertRaisesRegex(ValueError, 'separate'):
            runner.plan(changed_config)

    def test_frozen_identity_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(runner, 'ROOT', Path(temporary)), patch.object(runner, 'identity', return_value={'changed': True}):
            write_json(Path(temporary) / self.config['run_dir'] / 'run.json', {'identity': {'old': True}})
            with self.assertRaisesRegex(ValueError, 'changed'):
                runner.checked(self.config)

    def fixture(self, root):
        cfg = {'run_dir': 'source', 'baseline_dir': 'baseline', 'seeds': [422, 423],
               'conditions': {'language_paired': {}}, 'training': {'steps': 100, 'checkpoints': [0, 100]},
               'selection': {'max_retain_accuracy_drop': .05, 'max_retain_task_accuracy_drop': .10}}
        rows = examples(); ident = {'related_retain_ids': ['robot_01']}
        write_json(root / 'source/run.json', {'identity': ident})
        candidates = []
        def lines(path):
            import json
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        for step in (0, 100):
            candidates.append({'step': step, 'seeds': {str(s): candidate_metrics(rows, rows, cfg['selection']) for s in cfg['seeds']}})
            for seed in cfg['seeds']:
                cp = root / f'source/language_paired/seed_{seed}/step_{step}'
                lines(cp / 'validation.jsonl')
                (cp / 'weights').write_text(f'{seed}-{step}')
                write_json(cp / 'checkpoint.json', {'step': step, 'adapter_sha256': {'weights': sha256(cp / 'weights')}, 'validation_sha256': sha256(cp / 'validation.jsonl')})
        selection = {'condition': 'language_paired', 'step': 0, 'criterion': cfg['selection'], 'candidates': candidates,
                     'run_sha256': sha256(root / 'source/run.json'),
                     'adapters': {str(s): runner.read_json(root / f'source/language_paired/seed_{s}/step_0/checkpoint.json') for s in cfg['seeds']}}
        selected_path = root / 'source/language_paired/selection.json'; write_json(selected_path, selection)
        for seed in cfg['seeds']:
            pair = root / f'source/language_paired/seed_{seed}'
            write_json(root / f'source/smoke/language_paired/seed_{seed}/smoke.json', {'status': 'complete', 'identity': ident, 'reload_verified': True, 'frozen_sentinels_unchanged': True})
            write_json(pair / 'training.json', {'status': 'complete', 'steps': 100, 'frozen_sentinels_unchanged': True})
            hashes = {}
            for split in runner.SPLITS + runner.CONTROLS:
                path = pair / f'evaluation/{split}.jsonl'; lines(path); hashes[split] = sha256(path)
            write_json(pair / 'evaluation/evaluation.json', {'status': 'complete', 'selection_sha256': sha256(selected_path), 'prediction_sha256': hashes})
        return cfg, rows, ident

    def test_source_verification_rejects_corrupt_eval_and_changed_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, rows, ident = self.fixture(root)
            def checkpoint(config, condition, seed, step):
                cp = root / f'source/{condition}/seed_{seed}/step_{step}'
                return cp, runner.read_json(cp / 'checkpoint.json')
            with patch.object(runner, 'ROOT', root), patch.object(runner.training, 'checked', return_value={'identity': ident}), patch.object(runner.training, 'verified_checkpoint', side_effect=checkpoint), patch.object(runner.training, 'baseline', return_value=rows), patch.object(runner.training, 'manifest', return_value=rows):
                bound = runner.completed_source(cfg)
                self.assertIn('source/language_paired/seed_422/evaluation/eval.jsonl', bound)
                path = root / 'source/language_paired/seed_422/evaluation/eval.jsonl'
                path.write_text(path.read_text() + '\n')
                with self.assertRaisesRegex(ValueError, 'hash changed'):
                    runner.completed_source(cfg)
                selected = root / 'source/language_paired/selection.json'
                value = runner.read_json(selected); value['step'] = 100; write_json(selected, value)
                with self.assertRaisesRegex(ValueError, 'selection disagrees'):
                    runner.completed_source(cfg)

    def test_full_report_refuses_missing_paired_and_partial_is_explicit(self):
        old = yaml.safe_load((ROOT / 'week5_robots.yaml').read_text())
        paired = yaml.safe_load((ROOT / 'week6_robots_paired.yaml').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, rows, ident = self.fixture(root)
            config = {**self.config, 'run_dir': 'matrix'}
            write_json(root / 'matrix/run.json', {})
            old = {**old, 'run_dir': 'source', 'conditions': {'language_paired': {**paired['conditions']['language_paired']}}}
            # The report uses the verified snapshot, and always verifies a new paired source for a full report.
            saved = {'identity': {'week5_artifact_sha256': {}, 'paired_identity': ident}}
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'checked', return_value=saved), patch.object(runner, 'plan', return_value=(old, paired)), patch.object(runner.training, 'baseline', return_value=rows), patch.object(runner, 'completed_source', side_effect=FileNotFoundError('paired pending')):
                with self.assertRaises(FileNotFoundError):
                    runner.make_report(config)
                # Synthetic station-control rows need donor targets for the donor metric.
                for r in rows: r['donor_target'] = r['target']
                import json
                for path in (root / 'source').glob('*/seed_*/evaluation/*.jsonl'):
                    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                report = runner.make_report(config, existing_only=True)
                self.assertFalse(report['complete'])
                self.assertTrue(report['models']['language_paired']['no_update'])
                self.assertTrue((root / 'matrix/existing_matrix.csv').exists())
                self.assertFalse((root / 'matrix/transfer_matrix.json').exists())
                parsed = list(csv.DictReader(io.StringIO((root / 'matrix/existing_matrix.csv').read_text())))
                self.assertTrue(any(r['task'] == 'image_name' for r in parsed))

    def test_paired_stage_cannot_start_without_frozen_plan(self):
        with patch.object(runner, 'checked', side_effect=FileNotFoundError('init first')), patch.object(runner.training, 'train') as train:
            with self.assertRaises(FileNotFoundError):
                runner.paired_stage(self.config, 'train')
            train.assert_not_called()


if __name__ == '__main__':
    unittest.main()
