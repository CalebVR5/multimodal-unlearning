"""CPU preparation checks; mocked generation is not a T4/SDXL validation."""
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
import zipfile

from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_robot_generation_assets as builder
import robot_generation_runtime as runtime


class PreparedDatasetTest(unittest.TestCase):
    def setUp(self):
        self.spec = builder.build_spec()

    def test_balanced_attributes_and_no_split_or_group_assignment(self):
        entities = self.spec['entities']
        self.assertEqual(len({r['entity_id'] for r in entities}), 20)
        self.assertEqual(len({r['name'] for r in entities}), 20)
        self.assertEqual(Counter(r['role'] for r in entities), {r: 4 for r in self.spec['roles']})
        self.assertEqual(Counter(r['location'] for r in entities), {r: 4 for r in self.spec['locations']})
        self.assertEqual(len({(r['role'], r['location']) for r in entities}), 20)
        for r in entities:
            self.assertFalse({'forget', 'split', 'split_group', 'retain'} & set(r))
        for field in ('role', 'location'):
            for label in {r[field] for r in entities}:
                matched = [r for r in entities if r[field] == label]
                self.assertGreaterEqual(len({r['visual_features']['body_color'] for r in matched}), 3)
                self.assertGreaterEqual(len({r['visual_features']['body_shape'] for r in matched}), 3)

    def test_image_prompts_exclude_all_assigned_facts(self):
        facts = {r[field].casefold() for r in self.spec['entities'] for field in ('name', 'role', 'location')}
        for r in self.spec['entities']:
            for style in self.spec['variant_styles'].values():
                words = set(re.findall(r'[a-z]+', (r['image_prompt'] + style['suffix']).casefold()))
                self.assertFalse(facts & words)

    def test_questions_cover_all_tasks_without_binding_images_or_splits(self):
        questions = runtime.make_question_bank(self.spec)
        self.assertEqual(len(questions), 400)
        self.assertEqual(len({r['question_id'] for r in questions}), 400)
        for r in questions:
            self.assertFalse({'split', 'forget', 'split_group', 'image_path'} & set(r))
            self.assertEqual(r['requires_image'], r['task'].startswith('image_'))
            if r['task'].endswith('role'):
                self.assertIn('assigned', r['prompt'])
            if r['task'].endswith('location'):
                self.assertIn('station', r['prompt'])
        for task in {r['task'] for r in questions}:
            prompts = {family: {r['prompt'] for r in questions if r['task'] == task and r['wording_family'] == family} for family in 'ABCD'}
            for left, right in (('A','B'), ('A','C'), ('A','D'), ('B','C'), ('B','D'), ('C','D')):
                self.assertFalse(prompts[left] & prompts[right])

    def test_embedded_notebook_matches_assets_and_every_code_cell_compiles(self):
        notebook = builder.build_notebook(self.spec)
        self.assertEqual(notebook, json.loads((ROOT / 'scripts/generate_robots_v3_colab.ipynb').read_text()))
        self.assertEqual(self.spec, json.loads((ROOT / 'data/robots_v3/entities_and_prompts.json').read_text()))
        namespace = {}
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                compile(source, f'cell_{i}', 'exec')
                self.assertEqual(cell['outputs'], [])
                if source.startswith('import json\nSPEC = '):
                    with redirect_stdout(io.StringIO()):
                        exec(source, namespace)
        self.assertEqual(namespace['SPEC'], self.spec)
        bank = [json.loads(line) for line in (ROOT / 'data/robots_v3/question_bank.jsonl').read_text().splitlines()]
        self.assertEqual(bank, runtime.make_question_bank(self.spec))


class MockPipeline:
    def __init__(self):
        self.calls = 0
    def __call__(self, **kwargs):
        self.calls += 1
        seed = kwargs['generator']
        size = (kwargs['width'], kwargs['height']) if 'width' in kwargs else kwargs['image'].size
        image = Image.new('RGB', size, (seed % 251, (seed // 251) % 251, seed // 63001 % 251))
        draw = ImageDraw.Draw(image)
        draw.rectangle((3, 3, 25, 35), fill='white')
        draw.line((0, seed % size[1], size[0] - 1, (seed + 9) % size[1]), fill='black', width=2)
        return types.SimpleNamespace(images=[image])


class ResumeAndExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'mock_dataset'
        self.root.mkdir()
        self.spec = builder.build_spec()
        self.config = copy.deepcopy(self.spec['generation_defaults'])
        self.config.update(width=64, height=64)
        self.pipe = MockPipeline()

    def tearDown(self):
        self.temp.cleanup()

    def generate(self, entity, variant):
        anchor = self.root / 'images' / entity['entity_id'] / 'variant_1.png'
        job = runtime.make_job(self.spec, self.config, entity, variant,
                               anchor_hash=None if variant == 1 else runtime.file_hash(anchor))
        with redirect_stdout(io.StringIO()):
            path = runtime.generate_image(self.pipe, job, self.root, generator_factory=lambda seed: seed, gpu_metrics=lambda: {'mock': True})
        return path, job

    def test_resume_skips_pipeline_but_changed_seed_and_tampered_bytes_fail(self):
        entity = self.spec['entities'][0]
        path, job = self.generate(entity, 1)
        self.generate(entity, 1)
        self.assertEqual(self.pipe.calls, 1)
        changed = {**job, 'seed': job['seed'] + 1}
        with self.assertRaisesRegex(ValueError, 'Stale'):
            runtime.generate_image(self.pipe, changed, self.root, generator_factory=lambda seed: seed, gpu_metrics=lambda: {})
        path.write_bytes(b'corrupted PNG')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.generate(entity, 1)

    def test_incomplete_metadata_pair_and_changed_anchor_are_rejected(self):
        entity = self.spec['entities'][0]
        path, _ = self.generate(entity, 1)
        variant_job = runtime.make_job(self.spec, self.config, entity, 2, anchor_hash='wrong')
        with self.assertRaisesRegex(ValueError, 'approved anchor'):
            runtime.generate_image(self.pipe, variant_job, self.root, generator_factory=lambda seed: seed, gpu_metrics=lambda: {})
        path.with_suffix('.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.generate(entity, 1)

    def test_complete_mock_collection_inventory_reviews_and_archive_checksums(self):
        for entity in self.spec['entities']:
            for variant in range(1, 5):
                self.generate(entity, variant)
        inventory = runtime.verify_outputs(self.root, self.spec, self.config)
        self.assertEqual(len(inventory), 80)
        self.assertTrue(all('split' not in r and 'forget' not in r for r in inventory))
        review = runtime.initialize_review(self.root, self.spec)
        original = review.read_text()
        review.write_text(original + '# manual review retained\n')
        runtime.initialize_review(self.root, self.spec)
        self.assertEqual(review.read_text(), original + '# manual review retained\n')
        runtime.contact_sheet(self.root, self.spec, [1,2,3,4], self.root / 'qa/all.png')
        archive = runtime.export_archive(self.root)
        with zipfile.ZipFile(archive) as handle:
            checksums = handle.read('mock_dataset/SHA256SUMS.txt').decode()
            import hashlib
            for line in checksums.splitlines():
                digest, relative = line.split(maxsplit=1)
                self.assertEqual(hashlib.sha256(handle.read(f'mock_dataset/{relative}')).hexdigest(), digest)
            self.assertFalse(any(name.endswith('.tmp') for name in handle.namelist()))

    def test_generation_plan_change_requires_new_run(self):
        path = self.root / 'plan.json'
        runtime.save_or_check_json(path, {'seed': 1})
        runtime.save_or_check_json(path, {'seed': 1})
        with self.assertRaisesRegex(ValueError, 'new RUN_TAG'):
            runtime.save_or_check_json(path, {'seed': 2})

    def test_scheduler_resume_ignores_default_key_order_and_json_tuple_conversion(self):
        path = self.root / 'scheduler_config.json'
        saved = {'beta_start': 0.00085, 'trained_betas': [0.1, 0.2],
                 '_use_default_values': ['timestep_spacing', 'prediction_type']}
        runtime.save_json(path, saved)
        before = path.read_bytes()
        current = {'beta_start': 0.00085, 'trained_betas': (0.1, 0.2),
                   '_use_default_values': ['prediction_type', 'timestep_spacing']}
        runtime.save_or_check_scheduler_config(path, current)
        self.assertEqual(path.read_bytes(), before)

    def test_scheduler_resume_still_rejects_real_parameter_changes(self):
        path = self.root / 'scheduler_config.json'
        runtime.save_or_check_scheduler_config(path, {'beta_start': 0.00085})
        with self.assertRaisesRegex(ValueError, 'beta_start'):
            runtime.save_or_check_scheduler_config(path, {'beta_start': 0.001})


if __name__ == '__main__':
    unittest.main()
