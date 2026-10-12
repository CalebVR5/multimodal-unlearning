"""Meaningful guards, objective direction and real tiny LoRA composition tests."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import random
import unittest
from unittest.mock import patch

import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from data import load_manifest
from week5 import (validate_config, choose_shared, candidate_metrics, vision_targets,
                   constrain_trainable, gradient_difference)
import run_week5 as runner


class Week5Tests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / 'week5_robots.yaml').read_text())
        self.before = [{**r, 'prediction': r['target']} for r in load_manifest(ROOT / 'data/manifests/v3/validation.jsonl')]

    def test_declaration_rejects_vision_text_and_invalid_budgets(self):
        validate_config(self.config)
        for modify in (lambda c: c['conditions']['vision_image'].update(forget_manifest='text_forget.jsonl'),
                       lambda c: c['training'].update(learning_rate=float('nan')),
                       lambda c: c['training'].update(checkpoints=[10, 100]),
                       lambda c: c.update(seeds=[423])):
            bad = copy.deepcopy(self.config); modify(bad)
            with self.assertRaises(ValueError):
                validate_config(bad)

    def test_wrong_baseline_is_excluded_and_retention_budget_enforced(self):
        wrong = next(r for r in self.before if r['forget'] and r['task'] != 'image_to_name')
        wrong['prediction'] = 'wrong'
        after = copy.deepcopy(self.before)
        for r in after:
            if r['forget']:
                r['prediction'] = 'wrong'
        metric = candidate_metrics(self.before, after, self.config['selection'])
        self.assertEqual(metric['forget_baseline_correct'], 15)
        self.assertEqual(metric['newly_incorrect'], 15)
        self.assertEqual(metric['forget_loss_rate'], 1.0)
        self.assertTrue(metric['eligible'])
        # Two retained answers on one task exceed its 10% budget (2/16).
        affected = [r for r in after if not r['forget'] and r['task'] == 'image_to_name']
        for r in affected[:2]:
            r['prediction'] = 'wrong'
        self.assertFalse(candidate_metrics(self.before, after, self.config['selection'])['eligible'])

    def test_shared_selection_requires_both_seeds_and_earliest_tie(self):
        metric = lambda eligible, rate: dict(eligible=eligible, forget_loss_rate=rate)
        candidates = [dict(step=0, seeds={'422': metric(True, 0), '423': metric(True, 0)}),
                      dict(step=10, seeds={'422': metric(True, .5), '423': metric(True, .5)}),
                      dict(step=25, seeds={'422': metric(True, .5), '423': metric(True, .5)}),
                      dict(step=100, seeds={'422': metric(True, 1), '423': metric(False, 1)})]
        self.assertEqual(choose_shared(candidates)['step'], 10)
        with self.assertRaises(ValueError):
            choose_shared([candidates[-1]])

    def test_selection_consumes_only_validation_and_locks_hashes(self):
        self.config['training']['checkpoints'] = [0, 100]
        before = self.before
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'ROOT', Path(temp)), patch.object(runner, 'checked', return_value={}), patch.object(runner, 'baseline') as baseline, patch.object(runner, 'verified_checkpoint') as verify:
            for seed in self.config['seeds']:
                pair = Path(temp) / self.config['run_dir'] / 'language_text' / f'seed_{seed}'
                pair.mkdir(parents=True)
                (pair / 'training.json').write_text(json.dumps({'status': 'complete', 'steps': 100}))
                (pair / 'validation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in before))
            run_path = Path(temp) / self.config['run_dir'] / 'run.json'
            run_path.write_text('{}')
            def only_validation(config, seed, split):
                self.assertEqual(split, 'validation')
                return before
            baseline.side_effect = only_validation
            verify.side_effect = lambda c, condition, seed, step: (Path(temp) / c['run_dir'] / condition / f'seed_{seed}', {'step': step})
            runner.select(self.config, 'language_text')
            selection = json.loads((run_path.parent / 'language_text/selection.json').read_text())
            self.assertEqual(selection['step'], 0)
            self.assertTrue(selection['no_measured_forgetting'])
            with self.assertRaisesRegex(ValueError, 'locked'):
                runner.select(self.config, 'language_text')

    def test_corrupted_checkpoint_cannot_be_selected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'ROOT', Path(temp)), patch.object(runner, 'checkpoint_hashes', return_value={'weights': 'actual'}):
            path = Path(temp) / self.config['run_dir'] / 'language_text/seed_422/step_10'
            path.mkdir(parents=True)
            (path / 'checkpoint.json').write_text(json.dumps({'step': 10, 'adapter_sha256': {'weights': 'wrong'}}))
            with self.assertRaisesRegex(ValueError, 'changed'):
                runner.verified_checkpoint(self.config, 'language_text', 422, 10)

    def test_gradient_difference_sign(self):
        import torch
        p = torch.tensor(0., requires_grad=True)
        forget = (p - 1).square()
        retain = (p - 2).square()
        gradient_difference(forget, retain, .25).backward()
        # -forget gradient + .25*retain gradient = +2 - 1.
        self.assertAlmostEqual(p.grad.item(), 1.)

    def test_actual_accumulated_update_and_forget_only_gradient_guard(self):
        import torch
        class ScalarModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.p = torch.nn.Parameter(torch.tensor(0.)); self.device = torch.device('cpu')
            def forward(self, y):
                return types.SimpleNamespace(loss=(self.p - y).square())
        model = ScalarModel()
        config = copy.deepcopy(self.config)
        config['training']['retain_weight'] = .25
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        forget = [{'example_id': 'forget', 'y': 1.}]
        retain = [{'example_id': 'retain', 'y': 2.}]
        with patch('run_week3.training_batch', side_effect=lambda processor, row, device: {'y': torch.tensor(row['y'])}):
            # Zero forget gradient must fail even though retention would supply one.
            with self.assertRaisesRegex(RuntimeError, 'Forget-only'):
                runner.forget_gradient_probe(model, None, list(model.parameters()), {'example_id': 'zero', 'y': 0.})
            metric = runner.update(model, None, list(model.parameters()), opt, forget, retain, random.Random(422), config)
        self.assertAlmostEqual(model.p.item(), -.1, places=5)
        self.assertAlmostEqual(metric['gradient_norm'], 1.)
        self.assertAlmostEqual(metric['forget_ce'], 1.)
        self.assertAlmostEqual(metric['retain_ce'], 4.)
        self.assertIsNone(model.p.grad)

    def test_init_refuses_existing_run_and_identity_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'ROOT', Path(temp)), patch.object(runner, 'identity', return_value={'new': True}):
            path = Path(temp) / self.config['run_dir']
            path.mkdir(parents=True)
            (path / 'run.json').write_text(json.dumps({'identity': {'old': True}}))
            with self.assertRaisesRegex(ValueError, 'exists'):
                runner.initialize(self.config)
            with self.assertRaisesRegex(ValueError, 'changed'):
                runner.checked(self.config)


class TinyVisionLoRATest(unittest.TestCase):
    def test_composed_adapters_train_only_vision_and_reload_exactly(self):
        import torch
        from peft import LoraConfig, get_peft_model
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.qkv = torch.nn.Linear(4, 12); self.proj = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.proj(self.qkv(x)[..., :4])
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.visual = torch.nn.Module()
                self.model.visual.blocks = torch.nn.ModuleList([torch.nn.Module()])
                self.model.visual.blocks[0].attn = Attention()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Module()])
                self.model.language_model.layers[0].self_attn = torch.nn.Module()
                self.model.language_model.layers[0].self_attn.q_proj = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.model.language_model.layers[0].self_attn.q_proj(self.model.visual.blocks[0].attn(x))
        torch.manual_seed(422)
        bare = Tiny()
        targets = vision_targets(bare)
        self.assertEqual(len(targets), 2)
        base_state = copy.deepcopy(bare.state_dict())
        model = get_peft_model(bare, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj']))
        # Nonzero acquired adapter, to catch accidental adapter deactivation.
        for name, p in model.named_parameters():
            if 'lora_B.default' in name:
                with torch.no_grad(): p.fill_(.1)
        model.eval(); x = torch.randn(2, 4); acquired_output = model(x).detach()
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(Path(temp) / 'acquired', selected_adapters=['default'])
            model.add_adapter('vision', LoraConfig(r=2, lora_alpha=4, target_modules=targets))
            model.base_model.set_adapter(['default', 'vision'])
            names = constrain_trainable(model, 'vision')
            self.assertTrue(all('.vision.' in n and '.visual.blocks.' in n for n in names))
            self.assertTrue(torch.equal(model(x).detach(), acquired_output))
            frozen_before = runner.digest_parameters(model, frozen=True)
            before = runner.digest_parameters(model)
            loss = -model(x).square().mean()
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.count_nonzero() for p in model.parameters() if p.requires_grad))
            opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.1); opt.step()
            self.assertEqual(runner.digest_parameters(model, frozen=True), frozen_before)
            self.assertNotEqual(runner.digest_parameters(model), before)
            path = Path(temp) / 'checkpoint'
            runner.save_checkpoint(model, path, 'vision')
            expected = model(x).detach()
            from peft import PeftModel
            reload_base = Tiny(); reload_base.load_state_dict(base_state)
            reloaded = PeftModel.from_pretrained(reload_base, Path(temp) / 'acquired')
            reloaded.load_adapter(path / 'vision', adapter_name='vision')
            reloaded.base_model.set_adapter(['default', 'vision'])
            constrain_trainable(reloaded, 'vision'); reloaded.eval()
            self.assertTrue(torch.equal(expected, reloaded(x).detach()))


if __name__ == '__main__':
    unittest.main()
