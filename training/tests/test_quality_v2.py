"""Exercise v2 stochastic inputs and the reference-only experiment in temporary folders."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from PIL import Image
import numpy as np
import q1_extension as ext
from cv_data import make_folds
from data_integrity import scan_inventory, atomic_json
from data_loader import PathImageDataset
from cv_evaluate import transform, corruption_seed, conditions
from quality_pairing import pair_loader, epoch_seed
from test_shared_cv import TinyModel


class QualityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths, self.labels, self.groups = [], [], {}
        for i in range(48):
            label = i % 2
            name = 'OSCC/wdoscc' if label else 'Normal/normal'
            path = f'{name}_0_o-0-00-{i:03d}-001.png'
            dest = self.root/'images'/path
            dest.parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(np.random.default_rng(i).integers(0,256,(53,48,3),dtype=np.uint8)).save(dest)
            self.paths.append(path)
            self.labels.append(label)
            self.groups[path] = f'group-{i}'
        self.args = ext.parse_args(['train','--dataset','orchid','--experiment','reference_only',
            '--data-root',str(self.root/'images'),'--manifests',str(self.root/'m'),
            '--runs',str(self.root/'runs'),'--workers','0','--allow-cpu','--bootstraps','20'])
        self.cfg = ext.config_for(self.args)
        self.cfg.source_group_ids = self.groups

    def test_streams_and_sampling(self):
        def batches(workers=0, seed=1, epoch=1, ref=False):
            self.cfg.num_workers = workers
            loader = pair_loader(self.cfg,self.paths,self.labels,epoch_seed(seed,epoch),reference_only=ref)
            return tuple(torch.cat(v) for v in zip(*loader))
        x,y = batches()
        for workers in (0,4):
            z,t = batches(workers)
            self.assertTrue(torch.equal(z,x) and torch.equal(t,y))
        high,label = batches(ref=True)
        self.assertEqual(high.shape[1],1)
        self.assertTrue(torch.equal(high[:,0],x[:,0]) and torch.equal(y,label))
        self.assertFalse(torch.equal(x,batches(epoch=2)[0]))
        self.assertFalse(torch.equal(x,batches(seed=2)[0]))
        loader = pair_loader(self.cfg,self.paths,self.labels,11)
        self.assertFalse(torch.equal(loader.dataset[0,0][0][1],loader.dataset[1,0][0][1]))
        loader.dataset.low = loader.dataset.high
        images = loader.dataset[0,0][0]
        self.assertTrue(torch.equal(images[0], images[1]))

    def test_evaluation(self):
        for ds in ('alexandria','orchid'):
            self.cfg.cv_dataset=ds
            def image(c,r,reverse=False):
                paths=self.paths[::-1] if reverse else self.paths
                labels=self.labels[::-1] if reverse else self.labels
                obj=PathImageDataset(self.cfg.train_data_path,paths,labels,transform(self.cfg,c),
                                     fixed_seed=corruption_seed(self.cfg,c,r))
                return obj[-1 if reverse else 0][0]
            for c,r in conditions():
                a=image(c,r)
                self.cfg.seed=3
                self.assertTrue(torch.equal(a,image(c,r,True)))
                self.cfg.seed=1
            self.assertFalse(torch.equal(image('low',0),image('low',1)))

    def test_actual_joint_masks_and_matching(self):
        from scripts.audit_quality_v2 import gates
        for ds in ('alexandria','orchid'):
            self.cfg.cv_dataset = ds
            loader = pair_loader(self.cfg,self.paths,self.labels,epoch_seed(2,3))
            training = loader.dataset
            pipeline = transform(self.cfg,'low')
            fixed = self.cfg.quality_eval_seed
            validation = PathImageDataset(self.cfg.train_data_path,self.paths,self.labels,
                                          pipeline,fixed_seed=fixed)
            masks, v_masks, flips = set(), set(), set()
            # Replay production calls on synthetic fields, including replacements.
            for draw in range(256):
                i = draw % len(self.paths)
                training[draw,i]
                flags = tuple(bool(op.params) for op in training.low.transforms if op.p==.5)
                masks.add(flags)
                flips.add(tuple(bool(op.params) for op in training.geometry.transforms if op.p==.5))
                self.assertEqual(flags, tuple(gates(training.low, 'train',ds,epoch_seed(2,3),
                                                    self.paths[i],draw,'low')[:4]))
                validation.fixed_seed = fixed+draw
                validation[i]
                v_masks.add(tuple(bool(op.params) for op in pipeline.transforms if op.p==.5))
            self.assertEqual((len(masks),len(v_masks),len(flips)),(16,16,8))
            validation.fixed_seed = fixed
            for name in ext.EXPERIMENTS:
                cfg = ext.config_for(ext.parse_args(['train','--experiment',name,'--dataset',ds]))
                other = PathImageDataset(self.cfg.train_data_path,self.paths,self.labels,
                                         transform(cfg,'low'),fixed_seed=corruption_seed(cfg,'low',0))
                self.assertTrue(torch.equal(validation[0][0],other[0][0]))

    def test_reference_objective(self):
        t=torch.tensor([1,0])
        z=torch.randn(2,1,2,requires_grad=True)
        loss,ce,js=ext.training_objective('reference_only',z,t)
        self.assertTrue(torch.equal(loss,torch.nn.functional.cross_entropy(z[:,0],t)))
        self.assertEqual(js.item(),0)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):
            ext.training_objective('reference_only',z.expand(-1,2,-1),t)

    def test_control_end_to_end(self):
        evidence=dict(map_sha256='synthetic',review_note='fixture only',review_note_sha256='synthetic')
        for i,m in enumerate(make_folds(scan_inventory(self.root/'images'),'orchid',self.groups,evidence),1):
            atomic_json(self.root/'m/orchid'/f'fold{i}.json',m)
        with patch.object(ext,'MAX_EPOCHS',1), patch.object(ext,'build_model',lambda _:TinyModel()):
            ext.train_one(self.args)
            ext.train_one(self.args)
            d=ext.run_dir(self.args)
            self.assertEqual(json.loads((d/'completed.json').read_text())['identity']['settings']['images_per_pair'],1)
            ext.evaluate_one(self.args)
            self.assertEqual(len(list((d/'assessment').glob('predictions*.csv'))),28)
            with patch.object(ext,'make_plots'):
                for fold in (1,2,3):
                    for seed in (1,2,3):
                        if fold == seed == 1:
                            continue
                        self.args.fold, self.args.seed = fold, seed
                        ext.train_one(self.args)
                        ext.evaluate_one(self.args)
            self.assertEqual(len(ext.report_experiment(self.args)['metrics']),10)
