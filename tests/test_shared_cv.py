"""Synthetic integration and statistical regression checks for the shared protocol."""
import copy
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from config import get_config
from cv_protocol import arguments, job, spec
from cv_data import (make_folds, validate, eligible_inventory, read_group_map,
                     sampling_weights, verify)
from cv_evaluate import corruption_seed, transform, evaluate, conditions, make_plots, benchmark
from cv_report import weighted_statistics, group_draws, summarize, STAT_METRICS, load_experiment
from data_integrity import scan_inventory, checkpoint_provenance, atomic_json, file_hash, digest
from data_loader import group_key, get_dataloaders, get_internal_loader, PathImageDataset
from metrics import binary_metrics


class TinyModel(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        score = x.mean((1, 2, 3)) * self.scale
        return torch.stack([-score, score], 1)


class SharedCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / 'images'
        for label in ('Normal', 'OSCC'):
            (cls.root / label).mkdir(parents=True)
            for group in range(30):
                for image in range(2):
                    rng = np.random.default_rng(group * 7 + image + (1000 if label == 'OSCC' else 0))
                    pixels = rng.integers(0, 256, (40, 56, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(cls.root / label / f'First_Set_{label}_100x_{group * 5 + image}.png')
        cls.inventory = scan_inventory(cls.root)
        cls.raw = {p: group_key(p, 5) for p in cls.inventory}
        cls.folds = make_folds(cls.inventory, 'rahman', cls.raw, {'status': 'block_proxy'})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, arm='mixed', folder='run'):
        parent = Path(self.tmp.name) / folder
        parent.mkdir(exist_ok=True)
        manifest = parent / 'fold.json'
        atomic_json(manifest, self.folds[0])
        argv = arguments('rahman', 1, arm, 1, runs=str(parent), workers=0)
        argv += [f'--train_data_path={self.root}', f'--split_file={manifest}']
        return get_config(argv)

    def test_all_jobs_and_frozen_configuration(self):
        self.assertEqual(len({job(i) for i in range(1, 37)}), 36)
        self.assertEqual(job(1), ('alexandria', 'reference', 1, 1))
        self.assertEqual(job(36), ('orchid', 'mixed', 3, 3))
        for dataset, arm, fold, seed in (job(i) for i in range(1, 37)):
            c = get_config(arguments(dataset, fold, arm, seed))
            self.assertEqual(c.external_test_paths, [])
            self.assertEqual(c.monitor, 'auc')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            get_config(arguments('rahman', 1, 'mixed', 1) + ['--class_weighting=inverse'])

    def test_outer_coverage_and_group_separation(self):
        seen = set()
        for payload in self.folds:
            groups = validate(payload)
            self.assertFalse(seen.intersection(payload['test']))
            seen.update(payload['test'])
            parts = [{groups[p] for p in payload[s]} for s in ('train', 'val', 'test')]
            self.assertFalse(parts[0] & parts[1] | parts[0] & parts[2] | parts[1] & parts[2])
        self.assertEqual(seen, set(self.inventory))
        altered = copy.deepcopy(self.folds[0])
        altered['test'].append(altered['train'][0])
        with self.assertRaises(ValueError):
            validate(altered)

    def test_duplicate_curation_before_splitting(self):
        inventory = copy.deepcopy(self.inventory)
        normal = sorted(p for p in inventory if p.startswith('Normal/'))
        cancer = sorted(p for p in inventory if p.startswith('OSCC/'))
        inventory[cancer[0]]['pixel_sha256'] = inventory[normal[0]]['pixel_sha256']
        inventory[normal[5]]['pixel_sha256'] = inventory[normal[2]]['pixel_sha256']
        folds = make_folds(inventory, 'rahman', self.raw, {'status': 'block_proxy'})
        self.assertEqual(len(folds[0]['exclusions']), 3)
        for payload in folds:
            self.assertNotIn(normal[0], payload['group_ids'])
            validate(payload)

    def test_orchid_task_and_review_gate(self):
        names = {'Normal/normal_0_o-0-00-01-001.png': 'Normal',
                 'Normal/osmf_0_o-1-00-01-001.png': 'Normal',
                 'OSCC/mdoscc_0_o-3-00-01-001.png': 'OSCC'}
        eligible, omitted = eligible_inventory({p: {'label': label} for p, label in names.items()}, 'orchid')
        self.assertEqual(len(eligible), 2)
        self.assertEqual(len(omitted), 1)
        path = Path(self.tmp.name) / 'map.csv'
        with path.open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['file', 'group_id'])
            w.writerows((p, '') for p in eligible)
        with self.assertRaises(ValueError):
            read_group_map(path, eligible)
        payload = copy.deepcopy(self.folds[0])
        payload['meta']['dataset'] = 'orchid'
        with self.assertRaises(ValueError):
            validate(payload)

    def test_sampler_class_group_balance_and_arm_matching(self):
        paths = ['a', 'b', 'c', 'd'] * 2
        labels = [0, 0, 0, 1] * 2
        groups = {'a': 'g1', 'b': 'g1', 'c': 'g2', 'd': 'g3'}
        w = np.array(sampling_weights(paths, labels, groups))
        self.assertAlmostEqual(w[np.array(labels) == 0].sum(), w[np.array(labels) == 1].sum())
        self.assertAlmostEqual(w[[0, 1, 4, 5]].sum(), w[[2, 6]].sum())
        loaders = [get_dataloaders(self.config(arm), verbose=False)[0] for arm in ('reference', 'mixed')]
        self.assertEqual(list(loaders[0].sampler), list(loaders[1].sampler))
        self.assertEqual(len(loaders[0].sampler), 2 * len(self.folds[0]['train']))
        for loader in loaders:
            self.assertFalse(set(loader.dataset.rel_paths) & set(self.folds[0]['test']))
        self.assertNotIn('ImageCompression', repr(loaders[0].dataset.low.transform))
        self.assertIn('ImageCompression', repr(loaders[1].dataset.low.transform))

    def test_fixed_views_and_validation_identity(self):
        c = self.config()
        path = self.folds[0]['val'][0]
        label = int(path.startswith('OSCC/'))
        outputs = {}
        for condition, repeat in conditions():
            ds = PathImageDataset(str(self.root), [path], [label], transform(c, condition),
                                  fixed_seed=corruption_seed(c, condition, repeat))
            one, two = ds[0][0], ds[0][0]
            self.assertTrue(torch.equal(one, two))
            self.assertEqual(tuple(one.shape), (3, 256, 256))
            self.assertTrue(torch.isfinite(one).all())
            outputs[(condition, repeat)] = one
        self.assertFalse(torch.equal(outputs[('low', 0)], outputs[('low', 1)]))
        val, _ = get_internal_loader(c, 'val', quality='low')
        self.assertTrue(torch.equal(val.dataset[0][0], outputs[('low', 0)]))

    def test_vector_bootstrap_matches_explicit_repeated_samples(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([.2, .7, .7, .9, .2, .4])
        weights = np.array([[1, 1, 1, 1, 1, 1], [2, 1, 0, 2, 1, 3], [0, 0, 2, 1, 3, 1]])
        result = weighted_statistics(y, p, weights)
        for i, w in enumerate(weights):
            indices = np.repeat(np.arange(len(y)), w)
            m = binary_metrics(y[indices], p[indices])
            np.testing.assert_allclose(result[i], [m[k] for k in STAT_METRICS], atol=1e-12)
        counts, inverse = group_draws(y, ['mixed', 'neg', 'mixed', 'pos', 'neg', 'pos'],
                                      20, np.random.default_rng(1))
        self.assertTrue(np.array_equal(counts[:, inverse[0]], counts[:, inverse[2]]))

    def test_identical_arms_have_zero_paired_difference(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .4, .6, .9])
        predictions = {(arm, seed, condition, r): p.copy()
                       for arm in ('reference', 'mixed') for seed in (1, 2, 3)
                       for condition in ('reference', 'low')
                       for r in (range(1) if condition == 'reference' else range(3))}
        folds = {1: {'y': y, 'groups': ['a', 'b', 'c', 'd'], 'p': predictions}}
        report = summarize(folds, ['reference', 'low'], 20)
        delta = report['primary_low_auc_mixed_minus_reference']
        self.assertEqual((delta['estimate'], delta['low'], delta['high']), (0, 0, 0))

    def test_complete_report_loading_and_mismatched_run_rejection(self):
        root = Path(self.tmp.name) / 'report_fixture'
        manifests, runs = root / 'manifests', root / 'runs'
        for fold, payload in enumerate(self.folds, 1):
            atomic_json(manifests / 'rahman' / f'fold{fold}.json', payload)
            for arm in ('reference', 'mixed'):
                for seed in (1, 2, 3):
                    c = get_config(arguments('rahman', fold, arm, seed))
                    c.data_provenance = {'manifest_sha256': digest(payload),
                                         'dataset_sha256': digest(payload['inventory'])}
                    directory = runs / 'rahman' / arm / f'f{fold}' / f's{seed}' / 'results' / 'cv_evaluation'
                    directory.mkdir(parents=True)
                    record = {'complete': True, 'identity': {
                        'provenance': checkpoint_provenance(c),
                        'conditions': [list(x) for x in conditions()]}, 'entries': {}}
                    for condition, repeat in conditions():
                        key = f'{condition}_r{repeat}'
                        path = directory / f'{key}.csv'
                        with path.open('w', newline='') as stream:
                            writer = csv.writer(stream)
                            writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                            for name in payload['test']:
                                label = int(name.startswith('OSCC/'))
                                writer.writerow([name, label, .2 + .6 * label, payload['group_ids'][name]])
                        record['entries'][key] = {'file': path.name, 'sha256': file_hash(path)}
                    atomic_json(directory / 'evaluation.json', record)
        loaded = load_experiment(runs, manifests, 'rahman')
        self.assertEqual(sum(len(f['y']) for f in loaded.values()), len(self.inventory))
        report = summarize(loaded, ['reference', 'low'], 20)
        self.assertEqual(report['primary_low_auc_mixed_minus_reference']['estimate'], 0)
        make_plots(directory, record['entries'])
        self.assertTrue((directory / 'evaluation_curves.png').is_file())
        last = directory / 'evaluation.json'
        broken = copy.deepcopy(record)
        broken['complete'] = False
        atomic_json(last, broken)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            load_experiment(runs, manifests, 'rahman')
        broken = copy.deepcopy(record)
        broken['identity']['provenance']['shared_cv']['amp_requested'] = False
        atomic_json(last, broken)
        with self.assertRaisesRegex(ValueError, 'Protocol'):
            load_experiment(runs, manifests, 'rahman')

    def test_real_model_256_forward_backward(self):
        from model import MultiStreamWaveletNet
        model = MultiStreamWaveletNet(in_channels=3, embed_dim=128, num_classes=2, dropout=.2)
        x = torch.randn(2, 3, 256, 256)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 2))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_checkpoint_selection_is_mean_and_evaluation_resumes(self):
        import train
        c = self.config(folder='integration')
        c.num_epochs = 2  # Test-only shortened loop; the public CLI forbids this override.
        Path(c.checkpoint_path).parent.mkdir(parents=True)
        low_second = np.array([.1, .6, .4, .9])
        high_first = np.array([.1, .2, .8, .9])
        y = np.array([0, 0, 1, 1])
        # Epoch 1: mean AUC .5. Epoch 2: mean AUC .75, despite worse high AUC.
        passes = [(1., y, high_first), (1., y, 1 - high_first),
                  (1., y, low_second), (1., y, low_second)]
        with patch('train.get_config', return_value=c), patch('train.MultiStreamWaveletNet', TinyModel), \
             patch('train.run_validation', side_effect=passes):
            train.main()
        checkpoint = torch.load(c.checkpoint_path, weights_only=False)
        self.assertEqual(checkpoint['epoch'], 1)
        self.assertEqual(checkpoint['validation_quality_aggregation'], 'mean')
        with open(c.history_path, newline='') as stream:
            history = list(csv.DictReader(stream))
        self.assertIn('train_brier', history[0])
        self.assertIn('val_high_brier', history[0])
        self.assertIn('val_low_brier', history[0])
        with patch('cv_evaluate.MultiStreamWaveletNet', TinyModel):
            benchmark(c, repeats=2)
        timing = json.loads((Path(c.out_dir) / 'cpu_benchmark.json').read_text())
        self.assertEqual(timing['state_tensor_bytes'], 4)
        self.assertGreater(timing['forward_ms']['median'], 0)
        # Prediction persistence/resume uses a light test model, not fake clinical metrics.
        with patch('cv_evaluate.MultiStreamWaveletNet', TinyModel), \
             patch('cv_evaluate.conditions', return_value=[('reference', 0), ('low', 0)]), \
             patch('cv_evaluate.CONDITIONS', ('reference', 'low')), patch('cv_evaluate.make_plots'):
            evaluate(c)
            with patch('cv_evaluate.predict', side_effect=AssertionError('Completed inference repeated')):
                evaluate(c)
            record_path = Path(c.out_dir) / 'cv_evaluation' / 'evaluation.json'
            record = json.loads(record_path.read_text())
            self.assertTrue(record['complete'])
            prediction = record_path.parent / record['entries']['low_r0']['file']
            with prediction.open('a') as stream:
                stream.write('tampered')
            with self.assertRaises(ValueError):
                evaluate(c)


if __name__ == '__main__':
    unittest.main()
