"""Matched Q1 extension runner: MobileNetV3-Small baseline & consistency ablation.

Reuses the exact frozen manifests, paired quality training recipe, 10-condition
held-out evaluation, conditional group-bootstrap statistics, and single-threaded
CPU benchmark from context_study_runs_v1 without modifying any frozen study files.
"""
import argparse
import copy
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import albumentations as A
import cv2
import numpy as np
import PIL
import sklearn
import torch
import torchvision

from config import get_config
from context_assessment import peak_rss
from context_study import manifests_for, selected_device
from context_training import (
    ARTIFACTS, MAX_EPOCHS, METRICS, PAIRS_PER_BATCH, PATIENCE,
    check_completed, run_lock, save_best, save_history, save_torch,
)
from cv_evaluate import (
    METRICS as EVAL_METRICS, conditions, corruption_seed, make_plots,
    predict, read_predictions, subgroup_metrics, transform,
)
from cv_protocol import CONDITIONS, DATASETS, FOLDS, SEEDS, arguments
from data_integrity import atomic_json, atomic_output, digest, file_hash
from data_loader import PathImageDataset, _loader, get_internal_loader, load_or_create_splits
from metrics import binary_metrics
from model.MBC import MultiStreamWaveletNet
from model.context_net import (
    ARCHITECTURE as CONTEXT_ARCH, CONTEXT_SPEC, DeepResidualContext, MultiStreamWaveletNetContext,
)
from quality_pairing import epoch_seed, pair_loader, pair_objective
from quality_statistics import summarize
from train import run_validation, set_seed

ROOT = Path(__file__).resolve().parent
VERSION = 'q1_extension_study_v2'


class MultiStreamNoWaveletContext(MultiStreamWaveletNet):
    """Surgical Haar-DWT ablation: identical stem, MSDC, 2D spatial context,
    DeepResidualContext, and second-order AttentionFusion, without the DWT stream."""

    def __init__(self, in_channels=3, embed_dim=128, num_classes=2, dropout=0.2):
        super().__init__(in_channels, embed_dim, num_classes, dropout)
        del self.dwt
        self.stream_fuse = torch.nn.Sequential(
            torch.nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
            torch.nn.BatchNorm2d(embed_dim),
            torch.nn.ReLU(inplace=True),
        )
        torch.nn.init.kaiming_normal_(self.stream_fuse[0].weight, mode='fan_out', nonlinearity='relu')
        torch.nn.init.ones_(self.stream_fuse[1].weight)
        torch.nn.init.zeros_(self.stream_fuse[1].bias)
        self.stream_fuse.add_module('context', DeepResidualContext(embed_dim))

    def forward(self, x, return_embedding=False):
        stem_feat = self.stem(x)
        s2 = self.msdc(stem_feat)
        s3 = self.spatial_ctx(stem_feat)
        fused_spatial = self.stream_fuse(torch.cat([s2, s3], dim=1))
        fused_emb = self.norm(self.fusion(fused_spatial))
        if return_embedding:
            return fused_emb
        return self.classifier(fused_emb)


EXPERIMENTS = {
    'reference_only': {
        'architecture': CONTEXT_ARCH,
        'consistency_coefficient': 0.0,
        'description': 'Reference-only training, same validation selection and held-out conditions',
    },
    'mobilenetv3_small': {
        'architecture': 'MobileNetV3Small_RandomInit',
        'consistency_coefficient': 0.1,
        'description': 'Matched torchvision MobileNetV3-Small (random init, paired consistency lambda=0.1)',
    },
    'shufflenetv2_x0_5': {
        'architecture': 'ShuffleNetV2_x0_5_RandomInit',
        'consistency_coefficient': 0.1,
        'description': 'Parameter-matched torchvision ShuffleNetV2-0.5x (~344k params, random init, lambda=0.1)',
    },
    'efficientnet_b0': {
        'architecture': 'EfficientNetB0_RandomInit',
        'consistency_coefficient': 0.1,
        'description': 'Matched torchvision EfficientNet-B0 (~4.0M params, widely used in OSCC histopathology, lambda=0.1)',
    },
    'resnet18': {
        'architecture': 'ResNet18_RandomInit',
        'consistency_coefficient': 0.1,
        'description': 'Matched torchvision ResNet-18 (~11.2M params, standard histopathology CNN comparator, lambda=0.1)',
    },
    'ablation_no_consistency': {
        'architecture': CONTEXT_ARCH,
        'consistency_coefficient': 0.0,
        'description': 'Controlled ablation: MultiStreamWaveletNetContextV1 with paired views and lambda=0.0',
    },
    'ablation_no_context': {
        'architecture': 'MultiStreamWaveletNet_Base',
        'consistency_coefficient': 0.1,
        'description': 'Controlled ablation: base MultiStreamWaveletNet without DeepResidualContext (lambda=0.1)',
    },
    'ablation_no_wavelet': {
        'architecture': 'MultiStreamNoWaveletContextV1',
        'consistency_coefficient': 0.1,
        'description': 'Controlled ablation: removes Haar DWT stream while keeping MSDC, 2D context, DeepResidualContext, and lambda=0.1',
    },
}


def build_model(experiment):
    if experiment == 'mobilenetv3_small':
        return torchvision.models.mobilenet_v3_small(weights=None, num_classes=2)
    if experiment == 'shufflenetv2_x0_5':
        return torchvision.models.shufflenet_v2_x0_5(weights=None, num_classes=2)
    if experiment == 'efficientnet_b0':
        return torchvision.models.efficientnet_b0(weights=None, num_classes=2)
    if experiment == 'resnet18':
        return torchvision.models.resnet18(weights=None, num_classes=2)
    if experiment in ('reference_only', 'ablation_no_consistency'):
        return MultiStreamWaveletNetContext(in_channels=3, embed_dim=128, num_classes=2, dropout=0.2)
    if experiment == 'ablation_no_context':
        return MultiStreamWaveletNet(in_channels=3, embed_dim=128, num_classes=2, dropout=0.2)
    if experiment == 'ablation_no_wavelet':
        return MultiStreamNoWaveletContext(in_channels=3, embed_dim=128, num_classes=2, dropout=0.2)
    raise ValueError(f'Unknown experiment: {experiment}')


def task_to_spec(task):
    """Map Slurm array task ID 1..18 -> (dataset, fold, seed): 1-9 Alexandria, 10-18 ORCHID."""
    if task not in range(1, 19):
        raise ValueError('Task ID must be in 1..18 (1-9: alexandria, 10-18: orchid).')
    i = task - 1
    return tuple(DATASETS)[i // 9], (i % 9) // 3 + 1, i % 3 + 1


def run_dir(args):
    return Path(args.runs) / args.experiment / args.dataset / f'f{args.fold}' / f's{args.seed}'


def control_dir(args):
    return Path(args.runs) / args.experiment / args.dataset / '_protocol' / f'f{args.fold}_s{args.seed}'


def config_for(args):
    argv = arguments(args.dataset, args.fold, 'mixed', args.seed,
                     args.manifests, str(Path(args.runs) / args.experiment), args.workers)
    if args.data_root:
        argv.append('--train_data_path=' + args.data_root)
    config = get_config(argv)
    d = run_dir(args)
    config.checkpoint_path = str(d / 'best_model.pth')
    config.history_path = str(d / 'training_history.csv')
    config.out_dir = str(d / 'assessment')
    return config


def settings_for(config, experiment):
    spec = EXPERIMENTS[experiment]
    out = dict(
        version=VERSION,
        experiment=experiment,
        architecture=spec['architecture'],
        initialization='random',
        trainable_scope='all parameters',
        dataset=config.cv_dataset,
        fold=config.cv_fold,
        seed=config.seed,
        consistency_coefficient=spec['consistency_coefficient'],
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        min_delta=0.0,
        selection='mean_reference_low_validation_auc',
        early_stopping=True,
        pairs_per_batch=PAIRS_PER_BATCH,
        images_per_pair=2,
        samples_per_epoch='N source pairs = 2N image views',
        sampling='equal class then group within class then source, with replacement',
        optimizer='adamw',
        learning_rate=3e-4,
        weight_decay=1e-4,
        cosine_horizon=MAX_EPOCHS,
        min_lr=3e-6,
        class_weighting='none',
        label_smoothing=0,
        image_size=256,
        interpolation='area',
        quality_profile='independent_streams_v2',
        geometry='shared flips and right-angle rotation',
        validation_seed=config.quality_eval_seed,
        workers=config.num_workers,
        evaluation_scope='inner_validation_only',
        device_precision='bf16_if_supported_else_fp32',
    )
    if experiment == 'reference_only':
        out.update(images_per_pair=1, samples_per_epoch='N reference images',
                   training_views='reference only', objective='cross_entropy')
    if experiment in ('reference_only', 'ablation_no_consistency', 'ablation_no_wavelet'):
        out.update(context=dict(CONTEXT_SPEC), embed_dim=128, dropout=0.2)
    elif experiment == 'ablation_no_context':
        out.update(embed_dim=128, dropout=0.2)
    return out


def identity_for(config, experiment, device, amp_dtype):
    files = ('q1_extension.py', 'quality_pairing.py', 'config.py', 'cv_protocol.py', 'cv_evaluate.py',
             'cv_data.py', 'alexandria.py', 'data_loader.py', 'data_integrity.py', 'train.py', 'metrics.py',
             'model/__init__.py', 'model/MBC.py', 'model/context_net.py')
    return {
        'settings': settings_for(config, experiment),
        'data': config.data_provenance,
        'implementation': {p: file_hash(ROOT / p) for p in files},
        'environment': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'torchvision': torchvision.__version__,
            'numpy': np.__version__,
            'albumentations': A.__version__,
            'opencv': cv2.__version__,
            'pillow': PIL.__version__,
            'sklearn': sklearn.__version__,
            'device': str(device),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'amp_dtype': str(amp_dtype),
        },
    }


def compatible_resume(saved, current):
    s, c = copy.deepcopy(saved), copy.deepcopy(current)
    s['environment'].pop('gpu', None)
    c['environment'].pop('gpu', None)
    return s == c


def checked_fit(directory, config, experiment):
    completed = check_completed(directory)
    identity = completed['identity']
    if (identity['settings'] != settings_for(config, experiment)
            or any(file_hash(ROOT / name) != digest
                   for name, digest in identity['implementation'].items())
            or getattr(config, 'data_provenance', identity['data']) != identity['data']):
        raise RuntimeError('Incompatible completed fit. Use a fresh results directory.')
    return completed


def training_objective(experiment, outputs, targets):
    if experiment == 'reference_only':
        if outputs.shape != (len(targets), 1, 2):
            raise ValueError('Reference-only training requires one view per source')
        ce = torch.nn.functional.cross_entropy(outputs[:, 0].float(), targets)
        return ce, ce, ce.new_zeros(())
    return pair_objective(outputs, targets, EXPERIMENTS[experiment]['consistency_coefficient'])


def train_one(args):
    manifests_for(args)
    device = selected_device(args)
    config = config_for(args)
    splits, _, _, label_of = load_or_create_splits(config)
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    directory = run_dir(args)
    coefficient = EXPERIMENTS[args.experiment]['consistency_coefficient']
    reference_only = args.experiment == 'reference_only'

    with run_lock(directory):
        if (directory / 'completed.json').exists():
            print(f'Reusing completed {args.experiment}: {directory}', flush=True)
            return checked_fit(directory, config, args.experiment)

        run_path = directory / 'training_run.json'
        if run_path.exists():
            saved_identity = json.loads(run_path.read_text(encoding='utf-8'))['identity']
            # Preserve exact original numerical precision if resumed on a newer GPU family
            saved_amp = saved_identity['environment'].get('amp_dtype', 'None')
            amp_dtype = torch.bfloat16 if saved_amp == 'torch.bfloat16' else None
            probe_identity = identity_for(config, args.experiment, device, amp_dtype)
            if not compatible_resume(saved_identity, probe_identity):
                raise RuntimeError('Resume requires identical settings, data, core code, and precision.')
            run_identity = saved_identity
        elif any(p.name != '.run.lock' for p in directory.iterdir()):
            raise RuntimeError(f'Unrecognized existing output at {directory}; use a new --runs root.')
        else:
            run_identity = identity_for(config, args.experiment, device, amp_dtype)
            atomic_json(run_path, {
                'identity': run_identity,
                'train_sources': len(splits['train']),
                'validation_sources': len(splits['val']),
                'steps_per_epoch': math.ceil(len(splits['train']) / PAIRS_PER_BATCH),
            })

        set_seed(config.seed)
        model = build_model(args.experiment).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'{args.experiment} ({EXPERIMENTS[args.experiment]["architecture"]}): '
              f'{n_params:,} trainable parameters', flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=3e-6)
        state = dict(epoch=0, history=[], best_score=-float('inf'), best_epoch=0,
                     best_state=None, best_metrics=None, bad_epochs=0)
        resume_path = directory / 'last_state.pth'
        if resume_path.exists():
            state = torch.load(resume_path, map_location='cpu', weights_only=False)
            if not compatible_resume(state['identity'], run_identity):
                raise RuntimeError('Resume checkpoint identity differs.')
            model.load_state_dict(state['model_state_dict'], strict=True)
            optimizer.load_state_dict(state['optimizer_state_dict'])
            scheduler.load_state_dict(state['scheduler_state_dict'])
            save_history(directory, state['history'])
            save_best(directory, state, run_identity)
            print(f'Resuming {args.experiment} after completed epoch {state["epoch"]} '
                  f'on {torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"} '
                  f'(locked amp_dtype={amp_dtype}).', flush=True)

        val_loaders = {q: get_internal_loader(config, 'val', quality=q)[0] for q in ('high', 'low')}
        criterion, weights = torch.nn.CrossEntropyLoss(), torch.ones(2, device=device)
        labels = [label_of[p] for p in splits['train']]
        print(f'{args.experiment}: CE + {coefficient:g} * JSD; {PAIRS_PER_BATCH} sources/batch; '
              f'max {MAX_EPOCHS} epochs, patience {PATIENCE}; {device}, autocast={amp_dtype}.', flush=True)

        for epoch in range(state['epoch'] + 1, MAX_EPOCHS + 1):
            if state['bad_epochs'] >= PATIENCE:
                break
            seed = epoch_seed(config.seed, epoch)
            set_seed(seed)
            loader = pair_loader(config, splits['train'], labels, seed, PAIRS_PER_BATCH,
                                 reference_only=reference_only)
            model.train()
            sums, count, all_y, all_p = np.zeros(3), 0, [], []
            for views, targets in loader:
                views, targets = views.to(device), targets.to(device).long()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    outputs = model(views.flatten(0, 1)).reshape(len(targets), views.size(1), 2)
                    loss, ce, js = training_objective(args.experiment, outputs, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss; last committed epoch remains resumable.')
                loss.backward()
                optimizer.step()
                sums += np.array([loss.item(), ce.item(), js.item()]) * len(targets)
                count += len(targets)
                all_y.extend(targets.repeat_interleave(views.size(1)).cpu().tolist())
                all_p.extend(outputs.detach().float().softmax(-1)[..., 1].flatten().cpu().tolist())

            tr = binary_metrics(all_y, all_p)
            quality, val_losses = {}, {}
            for q, vloader in val_loaders.items():
                val_losses[q], y, p = run_validation(model, vloader, criterion, device, weights, 1, amp_dtype)
                quality[q] = binary_metrics(y, p)
            score = (quality['high']['auc'] + quality['low']['auc']) / 2
            if not np.isfinite(score):
                raise RuntimeError('Nonfinite validation AUC; cannot select a checkpoint.')
            scheduler.step()
            row = {
                'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
                'train_loss': float(sums[0] / count), 'train_ce': float(sums[1] / count),
                'train_js': float(sums[2] / count), 'consistency_coefficient': coefficient,
                'train_sources': count, 'train_pairs': 0 if reference_only else count,
                'optimizer_steps': math.ceil(count / PAIRS_PER_BATCH),
                **{f'train_{k}': tr[k] for k in METRICS},
                'val_loss': (val_losses['high'] + val_losses['low']) / 2,
                **{f'val_{q}_loss': value for q, value in val_losses.items()},
                **{f'val_{q}_{k}': quality[q][k] for q in quality for k in METRICS},
                **{f'val_{k}': (quality['high'][k] + quality['low'][k]) / 2 for k in METRICS},
            }
            improved = score > state['best_score']
            state['bad_epochs'] = 0 if improved else state['bad_epochs'] + 1
            if improved:
                state.update(best_score=score, best_epoch=epoch, best_metrics=quality,
                             best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            state['history'].append(row)
            state.update(epoch=epoch, identity=run_identity,
                         model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scheduler_state_dict=scheduler.state_dict())
            save_torch(resume_path, state)
            save_history(directory, state['history'])
            if improved:
                save_best(directory, state, run_identity)
            print(f'epoch {epoch:3d} | CE {row["train_ce"]:.4f} JS {row["train_js"]:.4f} | '
                  f'val AUC ref {quality["high"]["auc"]:.4f} low {quality["low"]["auc"]:.4f} '
                  f'mean {score:.4f} | Brier {row["val_brier"]:.4f} | '
                  f'patience {state["bad_epochs"]}/{PATIENCE}' + (' * best' if improved else ''), flush=True)

        model.load_state_dict(state['best_state'], strict=True)
        save_best(directory, state, run_identity)
        final_metrics = {}
        paths = splits['val']
        for q, vloader in val_loaders.items():
            _, y, p = run_validation(model, vloader, criterion, device, weights, 1, amp_dtype)
            if not np.array_equal(y, [label_of[name] for name in paths]):
                raise RuntimeError('Validation export order/labels changed.')
            final_metrics[q] = binary_metrics(y, p)
            with atomic_output(directory / f'validation_{q}.csv', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                writer.writerows((name, int(label), float(prob), config.source_group_ids[name])
                                 for name, label, prob in zip(paths, y, p))
        atomic_json(directory / 'best_validation.json', {
            'epoch': state['best_epoch'], 'selection_score': state['best_score'],
            'checkpoint_validation_metrics': state['best_metrics'],
            'recomputed_validation_metrics': final_metrics,
        })
        completed = {
            'identity': run_identity, 'best_epoch': state['best_epoch'],
            'epochs_completed': state['epoch'],
            'optimizer_steps': sum(r['optimizer_steps'] for r in state['history']),
            'stop_reason': 'patience' if state['bad_epochs'] >= PATIENCE else 'max_epochs',
            'artifacts': {name: file_hash(directory / name) for name in ARTIFACTS},
        }
        atomic_json(directory / 'completed.json', completed)
        print(f'Completed {args.experiment}; selected epoch {state["best_epoch"]}.', flush=True)
        return completed


def load_selected(args, config, device):
    d = run_dir(args)
    completed = checked_fit(d, config, args.experiment)
    checkpoint = torch.load(config.checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint['provenance'] != completed['identity'] or checkpoint['epoch'] != completed['best_epoch']:
        raise RuntimeError('Checkpoint provenance/epoch mismatch.')
    model = build_model(args.experiment).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval(), checkpoint, completed


def eval_identity(args, completed):
    d = run_dir(args)
    return {
        'version': VERSION,
        'experiment': args.experiment,
        'training_identity': completed['identity'],
        'training_completion_sha256': file_hash(d / 'completed.json'),
        'checkpoint_sha256': file_hash(d / 'best_model.pth'),
        'conditions': [list(x) for x in conditions()],
        'threshold': 0.5,
        'precision': 'fp32',
    }


def evaluate_one(args):
    payload = manifests_for(args)[args.fold]
    device = selected_device(args)
    config = config_for(args)
    splits, _, _, label_of = load_or_create_splits(config)
    with run_lock(control_dir(args)):
        model, _, completed = load_selected(args, config, device)
        paths = splits['test']
        labels = [label_of[p] for p in paths]
        groups = [config.source_group_ids[p] for p in paths]
        out = run_dir(args) / 'assessment'
        out.mkdir(parents=True, exist_ok=True)
        record_path = out / 'evaluation.json'
        eid = eval_identity(args, completed)
        record = {
            'identity': eid, 'complete': False, 'entries': {}, 'subgroup_metrics': {},
            'environment': {'torch': torch.__version__, 'device': str(device), 'platform': platform.platform()},
            'grouping_evidence': payload['meta']['grouping_evidence'],
        }
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding='utf-8'))
            if record['identity'] != eid:
                raise RuntimeError('Evaluation identity changed.')
        record['complete'] = False
        atomic_json(record_path, record)
        for condition, realization in conditions():
            key = f'{condition}_r{realization}'
            path = out / f'predictions_{key}.csv'
            if key in record['entries']:
                entry = record['entries'][key]
                if entry['file'] != path.name or file_hash(path) != entry['sha256']:
                    raise ValueError(f'Saved prediction changed: {path}')
                _, y, p = read_predictions(path, paths, labels, groups)
            else:
                print(f'[{args.experiment} {args.dataset} f{args.fold} s{args.seed}] Evaluating {key}', flush=True)
                ds = PathImageDataset(config.train_data_path, paths, labels,
                                      transform(config, condition),
                                      fixed_seed=corruption_seed(config, condition, realization))
                y, p = predict(model, _loader(ds, config, False), device)
                if not np.array_equal(y, labels):
                    raise ValueError('Prediction labels/order differ from manifest.')
                with atomic_output(path, newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                    writer.writerows(zip(paths, y.tolist(), p.tolist(), groups))
            record['entries'][key] = {
                'condition': condition, 'realization': realization,
                'file': path.name, 'sha256': file_hash(path),
                'metrics': binary_metrics(y, p),
            }
            record['subgroup_metrics'][key] = subgroup_metrics(paths, y, p, args.dataset)
            atomic_json(record_path, record)
        record['condition_means'] = {
            c: {m: float(np.mean([e['metrics'][m] for e in record['entries'].values() if e['condition'] == c]))
                for m in EVAL_METRICS} for c in CONDITIONS
        }
        make_plots(out, record['entries'])
        record['complete'] = True
        atomic_json(record_path, record)
        print(f'Evaluation complete: {record_path}', flush=True)
        return record


def benchmark_one(args):
    config = config_for(args)
    torch.set_num_threads(1)
    splits, _, _, labels = load_or_create_splits(config)
    with run_lock(control_dir(args)):
        model, checkpoint, completed = load_selected(args, config, torch.device('cpu'))
        paths = splits['val'][:20]
        ds = PathImageDataset(config.train_data_path, paths, [labels[p] for p in paths],
                              transform(config, 'reference'))
        example = ds[0][0].unsqueeze(0)
        forward, pipeline = [], []
        with torch.inference_mode():
            for _ in range(10):
                model(example)
            for i in range(args.benchmark_repeats):
                t0 = time.perf_counter()
                model(example)
                forward.append((time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter()
                model(ds[i % len(ds)][0].unsqueeze(0))
                pipeline.append((time.perf_counter() - t0) * 1000)
        out = run_dir(args) / 'assessment'
        out.mkdir(parents=True, exist_ok=True)
        export = out / 'inference_model.pth'
        save_torch(export, {
            'model_state_dict': checkpoint['model_state_dict'],
            'experiment': args.experiment,
            'architecture': EXPERIMENTS[args.experiment]['architecture'],
            'class_names': ['Normal', 'OSCC'], 'pos_idx': 1,
            'threshold': 0.5,
            'source_checkpoint_sha256': file_hash(config.checkpoint_path),
        })
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in model.state_dict().values()}
        result = {
            'identity': eval_identity(args, completed),
            'device': platform.processor(), 'platform': platform.platform(),
            'torch': torch.__version__, 'threads': 1, 'batch_size': 1, 'precision': 'fp32',
            'timed_repetitions': args.benchmark_repeats, 'warmup_repetitions': 10,
            'parameters': sum(p.numel() for p in model.parameters()),
            'state_tensor_bytes': sum(storages.values()),
            'inference_file_bytes': export.stat().st_size,
            'inference_file_sha256': file_hash(export),
            'peak_process_rss_bytes': peak_rss(),
            'forward_ms': {'median': float(np.median(forward)), 'p95': float(np.percentile(forward, 95))},
            'decode_preprocess_forward_ms': {'median': float(np.median(pipeline)), 'p95': float(np.percentile(pipeline, 95))},
        }
        atomic_json(out / 'cpu_benchmark.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return result


def report_experiment(args):
    payloads = manifests_for(args)
    expected = {f'{c}_r{r}' for c, r in conditions()}
    folds = {}
    for fold, payload in payloads.items():
        paths = payload['test']
        groups = [payload['group_ids'][p] for p in paths]
        y = np.array([int(payload['inventory'][p]['label'] == 'OSCC') for p in paths])
        probabilities, audit = {}, []
        for seed in SEEDS:
            run = copy.copy(args)
            run.fold, run.seed = fold, seed
            d = run_dir(run)
            completed = checked_fit(d, config_for(run), args.experiment)
            out = d / 'assessment'
            record = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            if record['identity'] != eval_identity(run, completed):
                raise ValueError(f'Evaluation does not match selected checkpoint: {out}')
            if not record.get('complete') or set(record['entries']) != expected:
                raise ValueError(f'Incomplete evaluation: {out}')
            for condition, realization in conditions():
                key = f'{condition}_r{realization}'
                entry = record['entries'][key]
                name = f'predictions_{key}.csv'
                if file_hash(out / name) != entry['sha256']:
                    raise ValueError(f'Hash mismatch: {out / name}')
                _, _, p = read_predictions(out / name, paths, y, groups)
                probabilities[(seed, condition, realization)] = p
            audit.append({
                'seed': seed, 'best_epoch': completed['best_epoch'],
                'epochs_completed': completed['epochs_completed'],
                'optimizer_steps': completed['optimizer_steps'],
            })
        folds[fold] = {'y': y, 'groups': groups, 'paths': paths, 'p': probabilities,
                       'runs': audit, 'grouping_evidence': payload['meta']['grouping_evidence']}

    out = Path(args.runs) / args.experiment / args.dataset / 'summary'
    with run_lock(out):
        result = summarize(folds, args.bootstraps)
        result.update(experiment=args.experiment, dataset=args.dataset, protocol=VERSION,
                      grouping_evidence=folds[1]['grouping_evidence'],
                      run_audit={f: d['runs'] for f, d in folds.items()})
        atomic_json(out / 'statistics.json', result)
        lines = [
            f'# {args.experiment} on {args.dataset}', '',
            '| Condition | AUC (95% interval) | Sensitivity | Specificity | Balanced accuracy | Brier |',
            '|---|---|---:|---:|---:|---:|',
        ]
        for name, m in result['metrics'].items():
            a = m['auc']
            lines.append(f'| {name} | {a["estimate"]:.4f} ({a["low"]:.4f}, {a["high"]:.4f}) | '
                         f'{m["sensitivity"]["estimate"]:.4f} | {m["specificity"]["estimate"]:.4f} | '
                         f'{m["balanced_accuracy"]["estimate"]:.4f} | {m["brier"]["estimate"]:.4f} |')
        with atomic_output(out / 'report.md', encoding='utf-8') as stream:
            stream.write('\n'.join(lines) + '\n')
        print('\n'.join(lines), flush=True)
        return result


def child_cmd(args, action, fold=None, seed=None):
    cmd = [sys.executable, '-u', str(ROOT / 'q1_extension.py'), action,
           '--experiment', args.experiment, '--dataset', args.dataset,
           '--runs', str(args.runs), '--manifests', str(args.manifests),
           '--workers', str(args.workers), '--bootstraps', str(args.bootstraps),
           '--benchmark-repeats', str(args.benchmark_repeats)]
    if action not in ('all', 'report'):
        cmd += ['--fold', str(fold or args.fold), '--seed', str(seed or args.seed)]
    if args.data_root:
        cmd += ['--data-root', args.data_root]
    if args.allow_cpu:
        cmd += ['--allow-cpu']
    return cmd


def run_all(args):
    manifests_for(args)
    selected_device(args)
    for fold in FOLDS:
        for seed in SEEDS:
            for action in ('train', 'evaluate'):
                print(f'\n=== {args.experiment} | {args.dataset} | {action} f{fold} s{seed} ===', flush=True)
                subprocess.run(child_cmd(args, action, fold, seed), check=True)
    subprocess.run(child_cmd(args, 'report'), check=True)
    subprocess.run(child_cmd(args, 'benchmark', 1, 1), check=True)


def train_eval_one(args):
    train_one(args)
    evaluate_one(args)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['all', 'train', 'evaluate', 'train_eval', 'report', 'benchmark'])
    p.add_argument('--experiment', required=True, choices=list(EXPERIMENTS))
    p.add_argument('--dataset', choices=list(DATASETS), default=None)
    p.add_argument('--fold', type=int, default=1, choices=list(FOLDS))
    p.add_argument('--seed', type=int, default=1, choices=list(SEEDS))
    p.add_argument('--task', type=int, default=None,
                   help='Slurm array task ID 1..18 (1-9: alexandria, 10-18: orchid). Overrides dataset/fold/seed.')
    p.add_argument('--runs', default=str(ROOT / 'results_quality_v2/extension'))
    p.add_argument('--manifests', default=str(ROOT / 'cv_manifests_v1'))
    p.add_argument('--data-root', default='')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--bootstraps', type=int, default=5000)
    p.add_argument('--benchmark-repeats', type=int, default=100)
    p.add_argument('--allow-cpu', action='store_true')
    args = p.parse_args(argv)
    if args.task is not None:
        args.dataset, args.fold, args.seed = task_to_spec(args.task)
    elif args.dataset is None:
        p.error('Provide either --dataset or --task (1..18).')
    return args


def main(argv=None):
    args = parse_args(argv)
    dispatch = {
        'all': run_all,
        'train': train_one,
        'evaluate': evaluate_one,
        'train_eval': train_eval_one,
        'report': report_experiment,
        'benchmark': benchmark_one,
    }
    dispatch[args.action](args)


if __name__ == '__main__':
    main()
