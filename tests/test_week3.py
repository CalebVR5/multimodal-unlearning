"""CPU checks for experiment isolation, scoring, and answer-token masking."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from week3 import audit, failure_review, score, sha256, write_json

spec = importlib.util.spec_from_file_location("run_week3", ROOT / "scripts/run_week3.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def row(eid, task, target, prediction, forget=False):
    return {"example_id": eid, "entity_id": "entity_01", "task": task,
            "route": "image_to_name" if task == "image_to_name" else "name_to_attribute" if task.startswith("name") else "image_to_attribute",
            "target": target, "prediction": prediction, "forget": forget}


class ScoresTest(unittest.TestCase):
    def test_descriptive_name_does_not_inflate_association_gate(self):
        rows = [row("name", "image_to_name", "A Pastry", "pastry"),
                row("location", "image_to_location", "Kyoto", "Tokyo", True),
                row("role", "name_to_role", "Artisan pastry", "Artisan pastry", True)]
        scores = score(rows)
        self.assertAlmostEqual(scores["overall"]["accuracy"], 2 / 3)
        self.assertEqual(scores["associations"]["accuracy"], 0.5)
        self.assertEqual(scores["group/forget"]["accuracy"], 0.5)
        self.assertEqual(scores["task/image_to_location"]["accuracy"], 0)

    def test_baseline_aware_review_and_malformed_flags(self):
        baseline = [row("a", "image_to_name", "Pastry", "Pastry"),
                    row("b", "image_to_location", "Kyoto", "Tokyo"),
                    row("c", "name_to_role", "Soup", "Stew")]
        trained = [row("a", "image_to_name", "Pastry", ""),
                   row("b", "image_to_location", "Kyoto", "Kyoto"),
                   {**row("c", "name_to_role", "Soup", "Soup\nExplanation"), "hit_token_limit": True}]
        result = failure_review(trained, baseline)
        self.assertEqual(len(result["base_already_correct"]), 1)
        self.assertEqual(len(result["regressions"]), 1)
        self.assertEqual(len(result["flagged_responses"]), 2)
        self.assertEqual(result["baseline_incorrect_subset_scores"]["associations"]["accuracy"], 0.5)
        with self.assertRaises(ValueError):
            failure_review(trained, baseline[:1])

    @unittest.skipUnless((ROOT / 'data/raw/entity_01/variant_1.png').exists(), 'Original food images are not included in the robot-only lab bundle')
    def test_frozen_audit_documents_wording_overlap(self):
        result = audit()
        self.assertEqual(result["counts"], {"train": 240, "validation": 150, "eval": 150})
        self.assertEqual(result["validation_test_prompt_overlap_count"], 0)
        self.assertEqual(audit("v1")["validation_test_prompt_overlap_count"], 120)

    def test_v2_only_changes_test_wording_and_matched_controls(self):
        for split in ("train", "validation", "robustness"):
            self.assertEqual((ROOT / f"data/manifests/{split}.jsonl").read_bytes(),
                             (ROOT / f"data/manifests/v2/{split}.jsonl").read_bytes())
        for split in ("eval", "related_retain"):
            old = [json.loads(line) for line in (ROOT / f"data/manifests/{split}.jsonl").read_text().splitlines()]
            new = [json.loads(line) for line in (ROOT / f"data/manifests/v2/{split}.jsonl").read_text().splitlines()]
            self.assertEqual(len(old), len(new))
            for before, after in zip(old, new):
                self.assertNotEqual(before.pop("prompt"), after.pop("prompt"))
                self.assertEqual(before, after)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args = argparse.Namespace(run_dir=self.root, seed=None)
        self.run = {"identity": {"settings": {"experiment": {"seeds": [422, 423], "epochs": 3, "gate": .85}}}, "model_revision": "pinned"}
        for seed in (422, 423):
            write_json(self.root / f"seed_{seed}/training.json", {"status": "complete"})
            for epoch, value in ((1, .7), (2, .9), (3, .9)):
                path = self.root / f"seed_{seed}/epoch_{epoch}"
                write_json(path / "epoch.json", {"validation_scores": {"associations": {"accuracy": value}}})
                write_json(path / "adapter_config.json", {})
                (path / "adapter_model.safetensors").write_bytes(b"unit-test fixture")

    def tearDown(self):
        self.temp.cleanup()

    def test_shared_epoch_uses_validation_and_earliest_tie(self):
        # No test prediction files exist: selection must work without them.
        with patch.object(runner, "checked_run", return_value=self.run), patch.object(runner, "require_baselines"):
            runner.select(self.args)
            selected = json.loads((self.root / "selection.json").read_text())
            self.assertEqual(selected["epoch"], 2)
            self.assertEqual(set(selected["adapters"]), {"422", "423"})
            with self.assertRaisesRegex(ValueError, "already locked"):
                runner.select(self.args)

    def test_failed_seed_blocks_selection(self):
        write_json(self.root / "seed_423/training.json", {"status": "failed"})
        with patch.object(runner, "checked_run", return_value=self.run), patch.object(runner, "require_baselines"):
            with self.assertRaisesRegex(ValueError, "Both seeds"):
                runner.select(self.args)

    def test_missing_baseline_blocks_training(self):
        with self.assertRaisesRegex(ValueError, "baselines"):
            runner.require_baselines(self.args, self.run)

    def test_final_evaluation_requires_selection_before_model_load(self):
        with patch.object(runner, "gpu"), patch.object(runner, "checked_run", return_value=self.run), patch.object(runner, "require_baselines"), patch.object(runner, "model_for") as model:
            with self.assertRaises(FileNotFoundError):
                runner.test(self.args)
            model.assert_not_called()

    def test_changed_configuration_rejected(self):
        write_json(self.root / "run.json", {"identity": {"settings": "old"}})
        with patch.object(runner, "current_identity", return_value={"settings": "new"}):
            with self.assertRaisesRegex(ValueError, "changed"):
                runner.checked_run(self.args)


class TokenMaskTest(unittest.TestCase):
    def test_only_answer_tokens_receive_labels_and_bad_prefix_fails(self):
        import torch
        class Batch(dict):
            def to(self, device):
                return self
        class Processor:
            bad = False
            def apply_chat_template(self, messages, **kwargs):
                tokens = [1, 2, 3] if len(messages) == 1 else [1, 2, 3, 4, 5]
                if self.bad and len(messages) > 1:
                    tokens[0] = 99
                return Batch(input_ids=torch.tensor([tokens]))
        processor = Processor()
        example = {"prompt": "Where?", "target": "Kyoto", "image_path": None}
        batch = runner.training_batch(processor, example, "cpu")
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, -100, 4, 5]])
        processor.bad = True
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            runner.training_batch(processor, example, "cpu")


class PilotReportTest(unittest.TestCase):
    def test_complete_report_distinguishes_gate_from_weak_route(self):
        # Synthetic predictions in a temporary fixture, never experiment results.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(run_dir=root)
            audited = {'benchmark_version': 'v2', 'validation_test_prompt_overlap_count': 0}
            run = {"model_id": "fixture", "model_revision": "fixture-sha",
                   "identity": {"audit": audited}}
            rows = [json.loads(line) for line in (ROOT / "data/manifests/v2/eval.jsonl").read_text().splitlines()]
            baseline = [{**r, "prediction": "unknown"} for r in rows]
            def save_predictions(path, predictions):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in predictions))
                write_json(path.with_suffix(".summary.json"), {})
            save_predictions(root / "baseline/eval.jsonl", baseline)
            selection = {"epoch": 2, "gate": .85, "adapters": {str(seed): {"path": f"seed_{seed}/epoch_2"} for seed in (422, 423)}}
            write_json(root / "selection.json", selection)
            for seed in (422, 423):
                trained = [{**r, "prediction": r["target"]} for r in rows]
                # 5 errors leave 115/120 associations correct, but one task is 25/30.
                wrong_ids = {r["example_id"] for r in rows if r["task"] == "image_to_location" and int(r["entity_id"].split("_")[-1]) <= 5}
                if seed == 423:
                    for r in trained:
                        if r["example_id"] in wrong_ids:
                            r["prediction"] = "unknown"
                directory = root / f"test/seed_{seed}"
                save_predictions(directory / "eval.jsonl", trained)
                locations = [r for r in trained if r["task"] == "image_to_location"]
                save_predictions(directory / "location_none.jsonl", locations)
                save_predictions(directory / "location_swapped.jsonl", [{**r, "donor_correct": False} for r in locations])
                write_json(directory / "evaluation.json", {"selection_sha256": sha256(root / "selection.json"),
                    "prediction_sha256": {name: sha256(directory / f"{name}.jsonl") for name in ("eval", "location_none", "location_swapped")}})
                write_json(root / f"seed_{seed}/epoch_2/epoch.json", {"validation_scores": score(trained)})
            with patch.object(runner, "checked_run", return_value=run), patch.object(runner, "require_baselines"), patch("builtins.print"):
                runner.report(args)
            report = json.loads((root / "report.json").read_text())
            self.assertTrue(report["association_gate_pass_both_seeds"])
            self.assertFalse(report["proceed_to_week4"])
            self.assertEqual(report["seeds"]["423"]["wrong_count"], 5)
            self.assertEqual(report["seeds"]["422"]["scores"]["associations"]["count"], 120)
            self.assertTrue((root / "test/seed_423/failure_review.json").exists())


if __name__ == "__main__":
    unittest.main()
