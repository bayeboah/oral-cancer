"""Synthetic end-to-end checks for the single-recipe study; no research runs."""
import copy
import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import context_study as study
import context_assessment as assessment
import context_statistics as statistics
import context_training as trainer
import test_shared_cv as fixtures
from cv_evaluate import conditions, read_predictions
from cv_data import make_folds
from data_integrity import atomic_json, file_hash, scan_inventory
from data_loader import load_or_create_splits


class ContextStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.SharedCVTests.setUpClass()
        cls.fixture = fixtures.SharedCVTests

    @classmethod
    def tearDownClass(cls):
        fixtures.SharedCVTests.tearDownClass()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for fold, payload in enumerate(self.fixture.folds, 1):
            atomic_json(self.root / 'manifests' / 'rahman' / f'fold{fold}.json', payload)
        self.args = study.parse_args(['train', '--dataset', 'rahman', '--allow-cpu', '--data-root', str(self.fixture.root),
                                     '--manifests', str(self.root / 'manifests'),
                                     '--runs', str(self.root / 'runs'), '--benchmark-repeats', '2',
                                     '--bootstraps', '20'])

    def test_epoch_commit_resume_matches_uninterrupted_training(self):
        config = study.config_for(self.args)
        splits, _, _, labels = load_or_create_splits(config, verbose=False)
        development = {k: splits[k] for k in ('train', 'val')}
        def fit(directory):
            return trainer.fit_variant(config, development, labels, directory,
                                       'consistency', torch.device('cpu'), None)
        original_save = trainer.save_history
        count = 0
        def interrupt(directory, history):
            nonlocal count
            count += 1
            if count == 2:
                raise KeyboardInterrupt('After atomic epoch commit')
            original_save(directory, history)
        with patch.object(trainer, 'MAX_EPOCHS', 3), \
             patch.object(trainer, 'MultiStreamWaveletNet', fixtures.TinyModel):
            fit(self.root / 'direct')
            with patch.object(trainer, 'save_history', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    fit(self.root / 'resumed')
            fit(self.root / 'resumed')
        full = torch.load(self.root / 'direct/last_state.pth', weights_only=False)
        resumed = torch.load(self.root / 'resumed/last_state.pth', weights_only=False)
        self.assertEqual(full['history'], resumed['history'])
        self.assertEqual(full['best_epoch'], resumed['best_epoch'])
        for key in full['model_state_dict']:
            self.assertTrue(torch.equal(full['model_state_dict'][key], resumed['model_state_dict'][key]))

    def test_single_recipe_cli_and_all_jobs(self):
        self.assertEqual(len({study.job(i) for i in range(1, 19)}), 18)
        self.assertEqual(study.job(1), ('alexandria', 1, 1))
        self.assertEqual(study.job(18), ('orchid', 3, 3))
        with self.assertRaises(ValueError):
            study.job(19)
        self.assertEqual(study.parse_args(['all']).dataset, 'alexandria')
        with self.assertRaises(SystemExit):
            study.parse_args(['all', '--fold', '1'])
        config = study.config_for(self.args)
        recipe = trainer.settings(config, 'consistency')
        self.assertEqual(recipe['optimizer'], 'adamw')
        self.assertEqual(recipe['consistency_coefficient'], .1)
        self.assertEqual(recipe['class_weighting'], 'none')
        self.assertEqual(recipe['patience'], 20)

    def test_manifest_gate_before_any_training(self):
        self.args.dataset = 'orchid'
        with self.assertRaisesRegex(RuntimeError, 'reviewed group map'):
            study.run_all(self.args)
        self.assertFalse(Path(self.args.runs).exists())
        self.args.dataset = 'rahman'
        payload = copy.deepcopy(self.fixture.folds[0])
        payload['meta']['fold'] = 2
        atomic_json(self.root / 'manifests/rahman/fold2.json', payload)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            study.manifests_for(self.args)

    def test_all_sequence_and_failure_stop(self):
        with patch.object(study, 'selected_device'), patch.object(subprocess, 'run') as run:
            study.run_all(self.args)
        calls = [c.args[0] for c in run.call_args_list]
        self.assertEqual(len(calls), 20)
        self.assertEqual([c[3] for c in calls], ['train', 'evaluate'] * 9 + ['report', 'benchmark'])
        self.assertEqual(calls[-1][calls[-1].index('--fold') + 1], '1')
        self.assertEqual(calls[-1][calls[-1].index('--seed') + 1], '1')
        self.assertTrue(all('--variant' not in c and '--arm' not in c for c in calls))
        for command in calls:
            study.parse_args(command[3:])
        with patch.object(study, 'selected_device'), patch.object(subprocess, 'run',
                side_effect=[None, subprocess.CalledProcessError(1, 'evaluation')]) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                study.run_all(self.args)
            self.assertEqual(run.call_count, 2)

    def test_train_evaluate_resume_integrity_and_cpu_export(self):
        with patch.object(trainer, 'MAX_EPOCHS', 2), \
             patch.object(trainer, 'MultiStreamWaveletNet', fixtures.TinyModel), \
             patch.object(assessment, 'MultiStreamWaveletNet', fixtures.TinyModel):
            study.train(self.args)
            # Exactly one fitted model, not two variants or separate quality models.
            self.assertEqual(len(list(Path(self.args.runs).rglob('best_model.pth'))), 1)
            predict = assessment.predict
            count = [0]

            def interrupted(*args, **kwargs):
                count[0] += 1
                if count[0] == 2:
                    raise RuntimeError('simulated interrupted inference')
                return predict(*args, **kwargs)

            with patch.object(assessment, 'predict', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'simulated'):
                    assessment.evaluate(self.args)
            with patch.object(assessment, 'predict', wraps=predict) as mock:
                record = assessment.evaluate(self.args)
                self.assertEqual(mock.call_count, 27)
            self.assertTrue(record['complete'])
            self.assertEqual(len(record['entries']), 28)
            out = study.directory(self.args) / 'assessment'
            rows, _, _ = read_predictions(out / 'predictions_low_r0.csv')
            self.assertEqual([r['file'] for r in rows], self.fixture.folds[0]['test'])
            self.assertFalse(set(r['file'] for r in rows) & set(self.fixture.folds[0]['train']))
            with patch.object(assessment, 'predict', side_effect=AssertionError('must reuse')):
                assessment.evaluate(self.args)
            result = assessment.benchmark(self.args)
            self.assertEqual(result['batch_size'], 1)
            exported = torch.load(out / 'inference_model.pth', weights_only=False)
            self.assertEqual(exported['threshold'], .5)
            self.assertEqual(exported['architecture'], trainer.ARCHITECTURE)
            self.assertEqual(exported['model_import'], 'model.context_net.MultiStreamWaveletNetContext')
            self.assertNotIn('optimizer_state_dict', exported)
            self.assertTrue((out / 'training_curves.png').is_file())
            with self.assertRaises(FileNotFoundError):
                statistics.load_experiment(self.args)  # Do not silently report one of nine runs.
            with (out / 'predictions_low_r0.csv').open('a') as stream:
                stream.write('tampered\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                assessment.evaluate(self.args)

    def populate_report_fixture(self):
        for fold in (1, 2, 3):
            for seed in (1, 2, 3):
                args = copy.copy(self.args)
                args.fold, args.seed = fold, seed
                config = study.config_for(args)
                splits, _, _, labels = load_or_create_splits(config, verbose=False)
                identity = trainer.identity(config, 'consistency', torch.device('cpu'), None)
                root = study.directory(args)
                root.mkdir(parents=True)
                for name in trainer.ARTIFACTS:
                    (root / name).write_text('synthetic fixture', encoding='utf-8')
                completed = {'identity': identity, 'best_epoch': 1, 'epochs_completed': 2,
                             'optimizer_steps': 2,
                             'artifacts': {name: file_hash(root / name) for name in trainer.ARTIFACTS}}
                atomic_json(root / 'completed.json', completed)
                spec = study.study_spec()
                atomic_json(study.control_directory(args) / 'study.json', spec)
                record = {'identity': assessment.evaluation_identity(args, completed, spec),
                          'complete': True, 'entries': {}}
                out = root / 'assessment'
                out.mkdir()
                for condition, realization in conditions():
                    key = f'{condition}_r{realization}'
                    path = out / f'predictions_{key}.csv'
                    with path.open('w', newline='', encoding='utf-8') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                        for p in splits['test']:
                            writer.writerow([p, labels[p], .8 if labels[p] else .2, config.source_group_ids[p]])
                    record['entries'][key] = {'file': path.name, 'sha256': file_hash(path),
                                              'condition': condition, 'realization': realization}
                atomic_json(out / 'evaluation.json', record)

    def test_complete_report_and_paired_uncertainty(self):
        self.populate_report_fixture()
        result = statistics.report(self.args)
        self.assertNotIn('mixed_minus_reference_training', result)
        for delta in result['degraded_minus_reference_image'].values():
            for interval in delta.values():
                np.testing.assert_allclose([interval['estimate'], interval['low'], interval['high']], 0, atol=1e-12)
        self.assertAlmostEqual(result['metrics']['reference']['auc']['estimate'], 1)
        self.assertAlmostEqual(result['metrics']['low']['brier']['estimate'], .04)
        self.assertEqual(sum(d['sources'] for d in result['test_units_by_fold'].values()), 120)
        # Repeats are not counted as additional source observations.
        self.assertEqual(len(result['fold_seed_realization_metrics']), 252)
        path = study.directory(self.args) / 'assessment/evaluation.json'
        record = json.loads(path.read_text())
        record['identity']['threshold'] = .8
        atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            statistics.load_experiment(self.args)

    def test_changed_study_rejected_before_resume(self):
        control = study.control_directory(self.args)
        atomic_json(control / 'study.json', {'version': 'other'})
        with patch.object(study, 'selected_device', return_value=torch.device('cpu')):
            with self.assertRaisesRegex(RuntimeError, 'implementation changed'):
                study.train(self.args)

    def test_orchid_same_recipe_and_grade_evaluation(self):
        images = self.root / 'orchid_images'
        raw = {}
        for index, (source, item) in enumerate(self.fixture.inventory.items()):
            label = item['label']
            category = 'normal' if label == 'Normal' else 'wdoscc'
            path = f'{label}/{category}_0_o-0-00-{index // 2:03d}-{index % 2:03d}.png'
            target = images / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.fixture.root / source, target)
            raw[path] = f'synthetic-group-{index // 2}'
        evidence = {'map_sha256': 'synthetic-test-only', 'review_note': 'Temporary generated test groups.',
                    'review_note_sha256': 'synthetic-test-only'}
        payloads = make_folds(scan_inventory(images), 'orchid', raw, evidence)
        for fold, payload in enumerate(payloads, 1):
            atomic_json(self.root / 'manifests' / 'orchid' / f'fold{fold}.json', payload)
        self.args.dataset, self.args.data_root = 'orchid', str(images)
        with patch.object(trainer, 'MAX_EPOCHS', 1), \
             patch.object(trainer, 'MultiStreamWaveletNet', fixtures.TinyModel), \
             patch.object(assessment, 'MultiStreamWaveletNet', fixtures.TinyModel):
            completed = study.train(self.args)
            result = assessment.evaluate(self.args)
        self.assertEqual(completed['identity']['settings']['optimizer'], 'adamw')
        self.assertEqual(completed['identity']['settings']['variant'], 'consistency')
        self.assertEqual(len(result['entries']), 28)
        self.assertIn('wdoscc', result['subgroup_metrics']['reference_r0'])


if __name__ == '__main__':
    unittest.main()
