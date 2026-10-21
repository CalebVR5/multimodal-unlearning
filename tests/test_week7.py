import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
import week7
import selectivity
import probes


def dev():
    return yaml.safe_load((ROOT / 'configs/week7/dev_b_capped.yaml').read_text())


class ConfigTests(unittest.TestCase):
    def test_generated_configs_valid(self):
        for path in (ROOT / 'configs/week7').glob('dev_*.yaml'):
            week7.validate_config(yaml.safe_load(path.read_text()))

    def test_role_fold_rules(self):
        c = dev(); c['fold'] = 2
        with self.assertRaises(ValueError):
            week7.validate_config(c)
        c = dev(); c['role'] = 'confirmatory'
        with self.assertRaises(ValueError):
            week7.validate_config(c)

    def test_control_rules(self):
        c = dev(); c['conditions']['control_vision_image']['control_for'] = 'language_text'
        with self.assertRaises(ValueError):
            week7.validate_config(c)
        c = dev(); del c['conditions']['control_vision_image']['control_for']
        with self.assertRaises(ValueError):
            week7.validate_config(c)

    def test_cap_required(self):
        c = dev(); del c['training']['forget_cap']
        with self.assertRaises(ValueError):
            week7.validate_config(c)


class ObjectiveTests(unittest.TestCase):
    def test_terms(self):
        self.assertEqual(week7.forget_term(2.0, 'gradient_difference'), -2.0)
        self.assertEqual(week7.forget_term(2.0, 'capped_ascent', cap=1.6), -1.6)
        self.assertEqual(week7.forget_term(1.0, 'capped_ascent', cap=1.6), -1.0)
        near = week7.forget_term(0.0, 'npo', beta=0.1, ref=0.0)
        far = week7.forget_term(100.0, 'npo', beta=0.1, ref=0.0)
        self.assertAlmostEqual(near, 20 * 0.6931471805599453, places=6)
        self.assertLess(far, 0.01)


def row(i, entity, task, target, prediction, forget):
    return dict(example_id=i, entity_id=entity, task=task, target=target, prediction=prediction, forget=forget)


class SelectionTests(unittest.TestCase):
    def test_choose_shared_prefers_earliest_on_tie_and_requires_eligibility(self):
        m = lambda eligible, rate: dict(eligible=eligible, forget_loss_rate=rate, selective_loss=rate)
        cands = [dict(step=10, seeds={'422': m(True, .2), '423': m(True, .2)}),
                 dict(step=25, seeds={'422': m(True, .2), '423': m(True, .2)}),
                 dict(step=50, seeds={'422': m(False, .9), '423': m(True, .9)})]
        self.assertEqual(week7.choose_shared(cands, week7.CRITERIA[0])['step'], 10)
        with self.assertRaises(ValueError):
            week7.choose_shared(cands[2:], week7.CRITERIA[0])

    def test_route_counts_recoveries_not_losses(self):
        before = [row('a', 'e1', 'name_to_role', 'x', 'wrong', True), row('b', 'e2', 'name_to_role', 'x', 'x', False)]
        after = [row('a', 'e1', 'name_to_role', 'x', 'x', True), row('b', 'e2', 'name_to_role', 'x', 'y', False)]
        c = selectivity.route_counts(before, after, {'e1'})
        self.assertEqual((c['forget']['text']['lost'], c['forget']['text']['recovered']), (0, 1))
        self.assertEqual(c['off_target']['text']['lost'], 1)

    def test_label_shift_flags_collapse(self):
        rows = [row(str(i), 'e', 'image_to_role', 'x', 'same', False) for i in range(4)]
        self.assertTrue(selectivity.label_shift(rows)['image_role']['collapsed'])


class FreezeTests(unittest.TestCase):
    def test_guard(self):
        c = dev(); c.update(role='confirmatory', fold=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'configs/week7').mkdir(parents=True)
            cfg = root / 'configs/week7/c.yaml'; cfg.write_text('a: 1\n')
            with self.assertRaises(ValueError):
                week7.frozen_guard(c, cfg, root, {})
            digest = week7.hashlib.sha256(cfg.read_bytes()).hexdigest()
            (root / week7.FROZEN_FILE).write_text(json.dumps({'configs': {'configs/week7/c.yaml': digest}, 'code_sha256': {'f': 'h'}}))
            week7.frozen_guard(c, cfg, root, {'f': 'h'})
            with self.assertRaises(ValueError):
                week7.frozen_guard(c, cfg, root, {'f': 'changed'})
            cfg.write_text('a: 2\n')
            with self.assertRaises(ValueError):
                week7.frozen_guard(c, cfg, root, {'f': 'h'})
        week7.frozen_guard(dev(), ROOT / 'configs/week7/dev_b_capped.yaml', ROOT, None)


class ProbeTests(unittest.TestCase):
    def test_manifests_are_frozen_and_balanced(self):
        built = probes.build_all(ROOT)
        for path, text in built.items():
            self.assertEqual((ROOT / path).read_text(), text)
            rows = [json.loads(l) for l in text.splitlines()]
            self.assertEqual(len(rows), 240)
            yes = sum(r['target'].lower() == 'yes' for r in rows)
            no = sum(r['target'].lower() == 'no' for r in rows)
            self.assertEqual(yes, no)


if __name__ == '__main__':
    unittest.main()
