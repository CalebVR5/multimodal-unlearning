"""Fold planning, labels and frozen-equivalence guards. CPU only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
import folds


def entity(i, role, station, color, shape):
    return {'entity_id': f'robot_{i:02d}', 'role': role, 'location': station,
            'visual_features': {'body_color': color, 'body_shape': shape, 'head_shape': 'round',
                                'eyes': 'one', 'antenna': 'short'}}


class PartitionTests(unittest.TestCase):
    def test_group_rule_needs_four_roles_four_stations_three_colors_and_shapes(self):
        good = [entity(1, 'a', 'w', 'red', 's1'), entity(2, 'b', 'x', 'blue', 's2'),
                entity(3, 'c', 'y', 'green', 's3'), entity(4, 'd', 'z', 'red', 's1')]
        self.assertTrue(folds.group_ok(good))
        self.assertFalse(folds.group_ok([good[0], good[1], good[2], {**good[3], 'role': 'a'}]))
        self.assertFalse(folds.group_ok([good[0], good[1], good[2], {**good[3], 'location': 'w'}]))
        self.assertFalse(folds.group_ok([good[0], good[1], {**good[2], 'visual_features': good[0]['visual_features']}, good[3]]))

    def test_real_benchmark_has_eight_strict_partitions_of_the_remaining_robots(self):
        entities = folds.load_entities()
        policy = folds.read_json(ROOT / folds.POLICY)
        plan = folds.plan_folds(entities, policy)
        self.assertEqual(plan['candidate_partitions'], 8)
        self.assertEqual(plan['candidate_groups'], 56)
        self.assertEqual(sorted(i for g in plan['folds'] for i in g), [e['entity_id'] for e in entities])
        self.assertEqual(plan['folds'][0], tuple(sorted(policy['forget_entity_ids'])))

    def test_choice_is_deterministic_and_seed_dependent(self):
        entities = folds.load_entities()
        policy = folds.read_json(ROOT / folds.POLICY)
        a = folds.plan_folds(entities, policy, 1)
        self.assertEqual(a, folds.plan_folds(entities, policy, 1))
        self.assertEqual({folds.plan_folds(entities, policy, s)['chosen_partition_index'] for s in range(40)}, set(range(8)))


class FrozenEquivalenceTests(unittest.TestCase):
    def test_fold_zero_related_pairs_match_the_frozen_policy(self):
        entities = folds.load_entities()
        policy = folds.read_json(ROOT / folds.POLICY)
        self.assertEqual(folds.related_pairs(entities, set(policy['forget_entity_ids'])), policy['related_retain_pairs'])

    def test_fold_zero_files_equal_frozen_week4_plan_and_v3_manifests(self):
        entities = folds.load_entities()
        policy = folds.read_json(ROOT / folds.POLICY)
        files = folds.fold_files(ROOT, 0, policy['forget_entity_ids'], entities, 'development')
        for name in folds.PLAN_FILES:
            self.assertEqual(files[f'{name}.jsonl'], (ROOT / folds.WEEK4_PLAN / f'{name}.jsonl').read_text(), name)
        for name in folds.EVAL_FILES:
            self.assertEqual(files[f'{name}.jsonl'], (ROOT / folds.MANIFEST_DIR / f'{name}.jsonl').read_text(), name)

    def test_other_folds_relabel_without_changing_prompts_targets_or_images(self):
        entities = folds.load_entities()
        plan = folds.plan_folds(entities, folds.read_json(ROOT / folds.POLICY))
        base = {r['example_id']: r for r in folds.read_rows(ROOT / folds.MANIFEST_DIR / 'validation.jsonl')}
        for k, ids in enumerate(plan['folds']):
            files = folds.fold_files(ROOT, k, ids, entities, 'x')
            rows = [json.loads(line) for line in files['validation.jsonl'].splitlines()]
            self.assertEqual(len(rows), 100)
            for r in rows:
                for key in ('prompt', 'target', 'image_path', 'task', 'entity_id'):
                    self.assertEqual(r[key], base[r['example_id']][key])
                self.assertEqual(r['forget'], r['entity_id'] in ids)
            self.assertEqual(sum(r['forget'] for r in rows), 20)  # 4 robots x 5 tasks


class WriteGuardTests(unittest.TestCase):
    def test_existing_fold_files_are_never_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folds.write_all({'a/b.json': 'one\n'}, root)
            self.assertEqual(folds.write_all({'a/b.json': 'one\n'}, root), 0)
            with self.assertRaises(ValueError):
                folds.write_all({'a/b.json': 'two\n'}, root)


class CommittedFoldTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / folds.OUT_DIR / 'fold_policy.json').is_file(), 'folds not built yet')
    def test_committed_folds_validate(self):
        problems, report = folds.validate(ROOT, check_images=False)
        self.assertEqual(problems, [])
        self.assertEqual(set(report['robustness_robots'].values()), {20})


if __name__ == '__main__':
    unittest.main()
