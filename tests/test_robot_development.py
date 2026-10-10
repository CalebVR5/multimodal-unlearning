"""Checks that the longer development attempt never consumes final predictions."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data import load_manifest
from week3 import score, sha256, write_json

spec = importlib.util.spec_from_file_location('development_runner', ROOT / 'scripts/run_week3.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class DevelopmentTest(unittest.TestCase):
    def setUp(self):
        self.config = runner.settings(argparse.Namespace(experiment_config=ROOT / 'week3_robots_long.yaml', base_config=None))
        self.run = {'identity': {'settings': self.config, 'audit': {'manifest_directory': 'data/manifests/v3'}},
                    'model_id': 'fixture', 'model_revision': 'pinned', 'baseline_software': {}}

    def test_long_run_changes_only_budget_probes_and_evaluation_policy(self):
        old = runner.settings(argparse.Namespace(experiment_config=ROOT / 'week3_robots.yaml', base_config=None))
        self.assertEqual(self.config['base'], old['base'])
        new_experiment = dict(self.config['experiment'])
        old_experiment = dict(old['experiment'])
        for key in ('run_dir', 'epochs', 'training_probe_epochs', 'evaluation_mode'):
            new_experiment.pop(key, None)
            old_experiment.pop(key, None)
        self.assertEqual(new_experiment, old_experiment)
        self.assertEqual(self.config['experiment']['epochs'], 20)
        self.assertEqual(self.config['experiment']['training_probe_epochs'], [1, 5, 10, 15, 20])

    def test_final_test_is_blocked_before_gpu_or_model_loading(self):
        with patch.object(runner, 'checked_run', return_value=self.run), patch.object(runner, 'gpu') as gpu, patch.object(runner, 'model_for') as model:
            with self.assertRaisesRegex(ValueError, 'final test is disabled'):
                runner.test(argparse.Namespace())
            gpu.assert_not_called()
            model.assert_not_called()

    def test_robot_model_uses_explicit_single_gpu_placement(self):
        self.assertEqual(self.config['base']['model']['device_map'], {'': 0})

    def test_model_loading_failure_allows_retry_but_prediction_failure_locks_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(run_dir=Path(temporary))
            hub = types.SimpleNamespace(model_info=lambda *a, **kw: types.SimpleNamespace(sha='pinned'))
            with patch.object(runner, 'gpu'), patch.object(runner, 'current_identity', return_value=self.run['identity']), patch.object(runner, 'software', return_value={}), patch.dict(sys.modules, {'huggingface_hub': hub}), patch.object(runner, 'model_for') as model, patch.object(runner, 'load_manifest', return_value=[]), patch.object(runner, 'predict') as predict:
                model.side_effect = RuntimeError('load failed')
                with self.assertRaisesRegex(RuntimeError, 'load failed'):
                    runner.baseline(args)
                self.assertFalse((args.run_dir / 'run.json').exists())
                predict.assert_not_called()

                model.side_effect = None
                model.return_value = (None, None)
                predict.side_effect = RuntimeError('prediction failed')
                with self.assertRaisesRegex(RuntimeError, 'prediction failed'):
                    runner.baseline(args)
                self.assertTrue((args.run_dir / 'run.json').exists())
                model.reset_mock()
                with self.assertRaisesRegex(ValueError, 'Run already exists'):
                    runner.baseline(args)
                model.assert_not_called()

    def test_validation_baseline_never_loads_eval(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(run_dir=Path(temporary))
            paths = []
            def manifest(path, **kwargs):
                paths.append(path.name)
                return []
            def predict(model, processor, rows, destination, max_tokens):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('')
            with patch.object(runner, 'gpu'), patch.object(runner, 'current_identity', return_value=self.run['identity']), patch.object(runner, 'model_for', return_value=(None, None)), patch.object(runner, 'load_manifest', side_effect=manifest), patch.object(runner, 'predict', side_effect=predict), patch.dict(sys.modules, {'huggingface_hub': types.SimpleNamespace(model_info=lambda *a, **kw: types.SimpleNamespace(sha='pinned'))}), patch('builtins.print'):
                runner.baseline(args)
            self.assertEqual(paths, ['validation.jsonl'])
            self.assertEqual(set(json.loads((args.run_dir / 'run.json').read_text())['baseline_sha256']), {'validation'})
            self.assertFalse((args.run_dir / 'baseline/eval.jsonl').exists())

    def test_complete_validation_baseline_is_sufficient_and_tampering_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(run_dir=Path(temporary))
            rows = load_manifest(ROOT / 'data/manifests/v3/validation.jsonl')
            path = args.run_dir / 'baseline/validation.jsonl'
            path.parent.mkdir(parents=True)
            path.write_text(''.join(json.dumps({**r, 'prediction': 'unknown'}) + '\n' for r in rows))
            write_json(path.with_suffix('.summary.json'), {})
            self.run['baseline_sha256'] = {'validation': sha256(path)}
            runner.require_baselines(args, self.run)
            path.write_text(path.read_text().replace('unknown', 'changed'))
            with self.assertRaisesRegex(ValueError, 'Baseline changed'):
                runner.require_baselines(args, self.run)

    def test_long_wrapper_ignores_stale_previous_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / 'previous_completed_run'
            new = root / 'new_development_run'
            env = {**os.environ, 'ROBOT_PYTHON': sys.executable,
                   'ROBOT_RUN_DIR': str(old), 'ROBOT_LONG_RUN_DIR': str(new),
                   'USER': '', 'LOGNAME': '',
                   'TORCHINDUCTOR_CACHE_DIR': str(root / 'inductor'),
                   'TRITON_CACHE_DIR': str(root / 'triton')}
            subprocess.run(['bash', str(ROOT / 'scripts/run_robot_week3_long.sh'), 'preflight'],
                           env=env, cwd=ROOT, check=True, capture_output=True, text=True)
            self.assertFalse(old.exists())
            result = json.loads((new / 'preflight.json').read_text())
            self.assertEqual(result['identity']['settings']['experiment']['epochs'], 20)
            self.assertEqual(result['identity']['settings']['experiment']['evaluation_mode'], 'validation_only')

    def test_development_report_cannot_claim_final_gate_or_read_test_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(run_dir=root)
            self.run['identity']['settings']['experiment']['epochs'] = 1
            rows = load_manifest(ROOT / 'data/manifests/v3/validation.jsonl')
            predicted = [{**r, 'prediction': r['target']} for r in rows]
            baseline = root / 'baseline/validation.jsonl'
            baseline.parent.mkdir(parents=True)
            baseline.write_text(''.join(json.dumps(r) + '\n' for r in predicted))
            # Poison final predictions: reading them would fail JSON parsing.
            (root / 'baseline/eval.jsonl').write_text('FINAL TEST MUST NOT BE READ')
            selection = {'epoch': 1, 'gate': .85, 'adapters': {}}
            for seed in (422, 423):
                checkpoint = root / f'seed_{seed}/epoch_1'
                write_json(checkpoint / 'epoch.json', {'mean_loss': .1, 'validation_scores': score(predicted)})
                write_json(checkpoint / 'adapter_config.json', {})
                (checkpoint / 'adapter_model.safetensors').write_bytes(b'fixture')
                (checkpoint / 'validation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in predicted))
                write_json(root / f'seed_{seed}/training.json', {'status': 'complete'})
                selection['adapters'][str(seed)] = {'path': f'seed_{seed}/epoch_1', 'sha256': runner.adapter_hashes(checkpoint)}
            write_json(root / 'selection.json', selection)
            with patch.object(runner, 'checked_run', return_value=self.run), patch.object(runner, 'require_baselines'), patch('builtins.print'):
                runner.report(args)
            report = json.loads((root / 'development_report.json').read_text())
            self.assertTrue(report['all_tasks_validation_ready_both_seeds'])
            self.assertFalse(report['final_test_performed'])
            self.assertFalse(report['proceed_to_week4'])
            self.assertFalse((root / 'report.json').exists())
            selection['adapters']['422']['sha256']['adapter_model.safetensors'] = 'tampered'
            write_json(root / 'selection.json', selection)
            with self.assertRaisesRegex(ValueError, 'Selected adapter changed'):
                runner.development_report(args, self.run)


if __name__ == '__main__':
    unittest.main()
