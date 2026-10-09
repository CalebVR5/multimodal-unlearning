"""CPU checks for frozen robot splits, group controls and the shared runner."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from data import load_manifest
from week3 import audit, location_donors, score, sha256, write_json
from robot_benchmark import audit_robots
from build_robot_manifests import assign_groups

spec = importlib.util.spec_from_file_location('robot_runner', ROOT / 'scripts/run_week3.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class FrozenRobotTest(unittest.TestCase):
    def test_preflight_and_balanced_training(self):
        result = audit('v3')
        self.assertEqual(result['counts'], {'train': 200, 'validation': 100, 'eval': 100})
        self.assertEqual(result['group_counts'], {'forget': 4, 'retain': 16})
        self.assertEqual(result['validation_test_prompt_overlap_count'], 0)
        rows = load_manifest(ROOT / 'data/manifests/v3/train.jsonl')
        self.assertEqual(set(Counter((r['entity_id'], r['task']) for r in rows).values()), {2})
        self.assertEqual(set(Counter(r['task'] for r in rows).values()), {40})

    def test_group_selection_is_reproducible_and_covers_four_labels(self):
        source = json.loads((ROOT / 'data/robots_v3_run02/entities_and_prompts.json').read_text())
        entities, eligible = assign_groups(source['entities'])
        frozen = json.loads((ROOT / 'data/robots_v3/frozen_entities.json').read_text())['entities']
        self.assertEqual(entities, frozen)
        selected = [e for e in entities if e['forget']]
        self.assertEqual(len(selected), 4)
        self.assertEqual(len({e['role'] for e in selected}), 4)
        self.assertEqual(len({e['location'] for e in selected}), 4)
        self.assertGreater(eligible, 1)

    def test_shared_station_donors_are_a_permutation_with_different_labels(self):
        rows = load_manifest(ROOT / 'data/manifests/v3/eval.jsonl')
        donors = location_donors(rows)
        self.assertEqual(len(donors), 20)
        self.assertEqual(len({r['entity_id'] for r in donors.values()}), 20)
        for row in rows:
            if row['task'] == 'image_to_location':
                donor = donors[row['example_id']]
                self.assertNotEqual(row['target'], donor['target'])
                self.assertNotEqual(row['entity_id'], donor['entity_id'])
        self.assertEqual(donors, location_donors(rows))
        locations = [r for r in rows if r['task'] == 'image_to_location']
        with self.assertRaisesRegex(ValueError, 'Cannot assign'):
            location_donors([{**r, 'target': 'same station'} for r in locations])

    def test_audit_rejects_leakage_even_if_manifest_checksum_was_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for line in (ROOT / 'data/SHA256SUMS_v3.txt').read_text().splitlines():
                _, relative = line.split(maxsplit=1)
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            shutil.copyfile(ROOT / 'data/SHA256SUMS_v3.txt', root / 'data/SHA256SUMS_v3.txt')
            path = root / 'data/manifests/v3/validation.jsonl'
            rows = load_manifest(path)
            rows[0]['wording_family'] = 'A'
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
            checksum = root / 'data/SHA256SUMS_v3.txt'
            updated = []
            for line in checksum.read_text().splitlines():
                digest, relative = line.split(maxsplit=1)
                updated.append(f"{sha256(path) if relative == 'data/manifests/v3/validation.jsonl' else digest}  {relative}\n")
            checksum.write_text(''.join(updated))
            with self.assertRaisesRegex(ValueError, 'family'):
                audit_robots(root)


class RobotRunnerTest(unittest.TestCase):
    def test_robot_config_pins_base_and_probes_without_changing_food_config(self):
        args = argparse.Namespace(experiment_config=ROOT / 'week3_robots.yaml', base_config=None)
        config = runner.settings(args)
        self.assertEqual(config['base']['data']['entity_count'], 20)
        self.assertEqual(config['base']['model']['revision'], '66285546d2b821cf421d4f5eb2576359d3770cd3')
        self.assertEqual(config['experiment']['training_probe_epochs'], [1, 5, 10])
        self.assertEqual(config['experiment']['epochs'], 10)
        args.experiment_config = ROOT / 'week3.yaml'
        self.assertEqual(runner.settings(args)['base']['data']['entity_count'], 30)

    def test_model_loading_uses_the_recorded_effective_config(self):
        effective = {'model': {'dtype': 'bfloat16', 'max_pixels': 123}}
        run = {'model_id': 'fixture', 'model_revision': 'pinned', 'baseline_software': {},
               'identity': {'settings': {'base': effective}}}
        model = types.SimpleNamespace(parameters=lambda: [])
        loader = Mock(return_value=(model, 'processor', 'fixture'))
        module = types.SimpleNamespace(load_model_and_processor=loader)
        with patch.dict(sys.modules, {'model_utils': module}), patch.object(runner, 'software', return_value={}):
            runner.model_for(run)
        loader.assert_called_once_with('fixture', revision='pinned', config=effective)

    def test_robot_report_uses_80_associations_and_20_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(run_dir=root)
            run = {'model_id': 'fixture', 'model_revision': 'fixture', 'identity': {'audit': audit('v3')}}
            rows = load_manifest(ROOT / 'data/manifests/v3/eval.jsonl')
            def save(path, values):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(r) + '\n' for r in values))
                write_json(path.with_suffix('.summary.json'), {})
            save(root / 'baseline/eval.jsonl', [{**r, 'prediction': 'unknown'} for r in rows])
            selection = {'epoch': 10, 'gate': .85, 'adapters': {str(seed): {'path': f'seed_{seed}/epoch_10'} for seed in (422, 423)}}
            write_json(root / 'selection.json', selection)
            for seed in (422, 423):
                predicted = [{**r, 'prediction': r['target']} for r in rows]
                if seed == 423:
                    wrong = [r for r in predicted if r['task'] == 'name_to_role'][:12]
                    for r in wrong:
                        r['prediction'] = 'unknown'
                destination = root / f'test/seed_{seed}'
                save(destination / 'eval.jsonl', predicted)
                locations = [r for r in predicted if r['task'] == 'image_to_location']
                save(destination / 'location_none.jsonl', [{**r, 'prediction': 'unknown'} for r in locations])
                save(destination / 'location_swapped.jsonl', [{**r, 'donor_correct': True} for r in locations])
                write_json(destination / 'evaluation.json', {'selection_sha256': sha256(root / 'selection.json'),
                    'prediction_sha256': {name: sha256(destination / f'{name}.jsonl') for name in ('eval', 'location_none', 'location_swapped')}})
                write_json(root / f'seed_{seed}/epoch_10/epoch.json', {'validation_scores': score(predicted)})
            with patch.object(runner, 'checked_run', return_value=run), patch.object(runner, 'require_baselines'), patch('builtins.print'):
                runner.report(args)
            report = json.loads((root / 'report.json').read_text())
            self.assertEqual(report['seeds']['423']['scores']['associations']['correct'], 68)
            self.assertEqual(report['seeds']['423']['scores']['associations']['count'], 80)
            self.assertTrue(report['association_gate_pass_both_seeds'])
            self.assertFalse(report['proceed_to_week4'])
            text = (root / 'report.md').read_text()
            self.assertIn('80 test questions', text)
            self.assertIn('0/100', text)
            self.assertNotIn('120 test questions', text)


if __name__ == '__main__':
    unittest.main()
