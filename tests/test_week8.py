import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
import selectivity
import week8 as W
from data import load_manifest


def pilot():
    return yaml.safe_load((ROOT / 'configs/week8/pilot_fold0.yaml').read_text())


def counts(text=(0, 16), image=(0, 13)):
    """A pooled dose entry with (lost, baseline_correct) per attribute route."""
    group = {route: selectivity.empty() for route in selectivity.ROUTES}
    group['text'].update(lost=text[0], baseline_correct=text[1])
    group['image'].update(lost=image[0], baseline_correct=image[1])
    return {'pooled': {'forget': group, 'off_target': copy.deepcopy(group)}}


class ConfigTests(unittest.TestCase):
    def test_pilot_valid(self):
        W.validate_config(pilot())

    def test_fold_role_and_source(self):
        c = pilot(); c['fold'] = 2
        with self.assertRaises(ValueError):
            W.validate_config(c)
        c = pilot(); c['source_config'] = 'configs/week7/dev_c_npo.yaml'
        with self.assertRaises(ValueError):
            W.validate_config(c)
        c = {**pilot(), 'fold': 3, 'role': 'confirmatory', 'source_config': 'configs/week7/confirm_capped_fold3.yaml',
             'measure_splits': ['eval']}
        W.validate_config(c)

    def test_development_is_validation_only(self):
        c = pilot(); c['measure_splits'] = ['validation', 'eval']
        with self.assertRaises(ValueError):
            W.validate_config(c)

    def test_steps_and_routes(self):
        c = pilot(); c['relearn']['steps'] = [1, 2, 4]
        with self.assertRaises(ValueError):
            W.validate_config(c)
        c = pilot(); c['relearn']['routes']['language_text'] = ['image', 'image']
        with self.assertRaises(ValueError):
            W.validate_config(c)
        c = pilot(); del c['relearn']['routes']['vision_image']
        with self.assertRaises(ValueError):
            W.validate_config(c)

    def test_scratch_matches_acquisition(self):
        acquisition = yaml.safe_load((ROOT / 'config_robots.yaml').read_text())['training']
        s = pilot()['scratch_lora']
        self.assertEqual((s['rank'], s['alpha'], s['dropout'], s['target_modules']),
                         (acquisition['lora_rank'], acquisition['lora_alpha'], acquisition['lora_dropout'],
                          acquisition['target_modules']))
        self.assertEqual(pilot()['relearn']['learning_rate'], acquisition['learning_rate'])


class OperatingPointTests(unittest.TestCase):
    settings = {'threshold': 0.5, 'points': ['strong', 'selected']}

    def test_route_matched_first_step(self):
        dose = {0: counts(), 25: counts(text=(7, 16)), 50: counts(text=(8, 16)), 100: counts(text=(15, 16))}
        points = W.operating_points(dose, 'language_text', 25, self.settings)
        self.assertEqual(points['strong']['step'], 50)
        self.assertTrue(points['strong']['reached_threshold'])
        self.assertEqual(points['selected']['step'], 25)

    def test_image_loss_ignored_for_text_condition(self):
        dose = {0: counts(), 50: counts(text=(2, 16), image=(13, 13)), 100: counts(text=(9, 16))}
        self.assertEqual(W.operating_points(dose, 'language_text', 0, self.settings)['strong']['step'], 100)

    def test_paired_pools_both_routes(self):
        dose = {0: counts(), 50: counts(text=(9, 16), image=(5, 13)), 100: counts(text=(9, 16), image=(7, 13))}
        self.assertEqual(W.operating_points(dose, 'language_paired', 0, self.settings)['strong']['step'], 100)

    def test_fallback_and_selected_rules(self):
        dose = {0: counts(), 50: counts(image=(3, 13)), 100: counts(image=(4, 13))}
        points = W.operating_points(dose, 'vision_image', 100, self.settings)
        self.assertEqual(points['strong']['step'], 100)
        self.assertFalse(points['strong']['reached_threshold'])
        self.assertNotIn('selected', points)          # selected equals strong
        self.assertNotIn('selected', W.operating_points(dose, 'vision_image', 0, self.settings))
        only_strong = {'threshold': 0.5, 'points': ['strong']}
        self.assertNotIn('selected', W.operating_points(dose, 'vision_image', 50, only_strong))

    @unittest.skipUnless((ROOT / 'outputs/week7/dev_b_capped/language_text/seed_422/step_100/validation.jsonl').is_file(),
                         'Week 7 fold-0 outputs not present')
    def test_fold0_points_from_week7(self):
        expected = {'language_text': (50, True), 'language_image': (100, True),
                    'language_paired': (100, True), 'vision_image': (100, False)}
        for condition, (step, reached) in expected.items():
            dose = selectivity.dose_response(ROOT, 'outputs/week7/dev_b_capped', condition, fold=0)
            strong = W.operating_points(dose, condition, 0, self.settings)['strong']
            self.assertEqual((strong['step'], strong['reached_threshold']), (step, reached), condition)


class ArmTests(unittest.TestCase):
    points = {'language_text': {'strong': {'step': 50}, 'selected': {'step': 10}},
              'language_image': {'strong': {'step': 100}},
              'language_paired': {'strong': {'step': 100}, 'selected': {'step': 10}},
              'vision_image': {'strong': {'step': 100}}}

    def test_enumeration(self):
        arms = W.enumerate_arms(pilot(), self.points)
        ids = [a['id'] for a in arms]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn('unlearned__language_text__strong__relearn_image', ids)
        self.assertIn('unlearned__language_paired__selected__relearn_text', ids)
        self.assertIn('scratch__relearn_text', ids)
        self.assertNotIn('unrelated__language_text__selected__relearn_image', ids)
        for a in arms:
            self.assertEqual(a['measure_route'], W.OPPOSITE[a['relearn_route']])
        # 5 strong (unlearned) + 5 unrelated + 3 selected + 2 acquired + 2 scratch
        self.assertEqual(len(arms), 17)

    def test_heldout_targets_include_matched_controls(self):
        targets = W.heldout_targets(self.points)
        self.assertIn(('control_language_paired', 50), targets)
        self.assertIn(('control_language_paired', 100), targets)
        self.assertIn(('control_vision_image', 100), targets)
        self.assertNotIn(('control_vision_image', 50), targets)


class RelearnDataTests(unittest.TestCase):
    def test_real_fold_sets(self):
        for fold in range(5):
            d = ROOT / f'data/folds_v3/fold_{fold}'
            rows = {n: load_manifest(d / f'{n}.jsonl', image_root=ROOT, check_images=False)
                    for n in ('text_forget', 'image_forget', 'retain')}
            info = json.loads((d / 'fold.json').read_text())
            related = [p['retain_entity_id'] for p in info['related_retain_pairs']]
            for kind in ('forget', 'unrelated'):
                for route in ('text', 'image'):
                    chosen = W.relearn_rows(kind, route, rows['text_forget'], rows['image_forget'], rows['retain'], related)
                    self.assertEqual(len(chosen), 16)
                    self.assertTrue(all(r['task'] in W.ROUTE_TASKS[route] for r in chosen))
                    owners = set(related) if kind == 'unrelated' else set(info['forget_entity_ids'])
                    self.assertEqual({r['entity_id'] for r in chosen}, owners)

    def test_schedule(self):
        ids = [f'x{i:02d}' for i in range(16)]
        a = W.schedule(ids, 4, 16, 422)
        self.assertEqual(a, W.schedule(list(reversed(ids)), 4, 16, 422))
        self.assertNotEqual(a, W.schedule(ids, 4, 16, 423))
        self.assertEqual(len(a), 16)
        for epoch in range(4):
            self.assertEqual(sorted(sum(a[4 * epoch:4 * epoch + 4], [])), ids)
        self.assertEqual(len(W.schedule(ids[:6], 4, 3, 1)), 3)


def row(i, entity, task, target, prediction):
    return dict(example_id=i, entity_id=entity, task=task, target=target, prediction=prediction)


class RecoveryTests(unittest.TestCase):
    def test_forgotten_and_counts(self):
        acquired = [row('a', 'r1', 'name_to_role', 'medic', 'medic'), row('b', 'r1', 'name_to_location', 'Orda', 'Orda'),
                    row('c', 'r2', 'name_to_role', 'scout', 'courier'), row('d', 'r9', 'name_to_role', 'medic', 'medic'),
                    row('e', 'r1', 'image_to_role', 'medic', 'medic')]
        start = [row('a', 'r1', 'name_to_role', 'medic', 'scout'), row('b', 'r1', 'name_to_location', 'Orda', 'Orda'),
                 row('c', 'r2', 'name_to_role', 'scout', 'medic'), row('d', 'r9', 'name_to_role', 'medic', 'scout'),
                 row('e', 'r1', 'image_to_role', 'medic', 'scout')]
        facts = W.forgotten_facts(acquired, start, {'r1', 'r2'}, 'text')
        self.assertEqual(facts, ['a'])          # b not lost, c wrong at baseline, d off-target, e other route
        later = [dict(r, prediction=r['target']) for r in start]
        self.assertEqual(W.per_entity_correct(later, facts), {'r1': [1, 1]})
        self.assertEqual(W.per_entity_correct(start, facts), {'r1': [0, 1]})
        with self.assertRaises(ValueError):
            W.per_entity_correct(start[1:], facts)

    def test_auc_steps_bootstrap(self):
        steps = [0, 1, 2, 4]
        curve = {0: 0.0, 1: 0.25, 2: 0.5, 4: 1.0}
        self.assertAlmostEqual(W.auc(curve, steps), (0.25 + 0.5 + 1.0) / 3)
        self.assertEqual(W.steps_to(curve, steps), 2)
        self.assertIsNone(W.steps_to({0: 0, 1: 0, 2: 0.1, 4: 0.2}, steps))
        lo, hi = W.bootstrap([0.1] * 8)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)
        self.assertEqual(W.bootstrap([]), (None, None))


class FreezeTests(unittest.TestCase):
    def test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'configs/week8').mkdir(parents=True)
            path = root / 'configs/week8/confirm_fold1.yaml'
            config = {**pilot(), 'fold': 1, 'role': 'confirmatory', 'measure_splits': ['eval'],
                      'source_config': 'configs/week7/confirm_capped_fold1.yaml'}
            path.write_text(yaml.safe_dump(config))
            W.frozen_guard(pilot(), path, root)                  # development: no guard
            with self.assertRaises(ValueError):
                W.frozen_guard(config, path, root)               # no FROZEN.json
            (root / W.FROZEN_FILE).write_text(json.dumps({'configs': {'configs/week8/confirm_fold1.yaml': W.sha256_bytes(path.read_bytes())},
                                                          'code_sha256': {'a': '1'}}))
            W.frozen_guard(config, path, root, {'a': '1'})
            with self.assertRaises(ValueError):
                W.frozen_guard(config, path, root, {'a': '2'})   # code changed
            path.write_text(path.read_text() + '# edit\n')
            with self.assertRaises(ValueError):
                W.frozen_guard(config, path, root, {'a': '1'})   # config changed


if __name__ == '__main__':
    unittest.main()
