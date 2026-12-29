"""Single-recipe AdamW study: train, evaluate, report and benchmark each dataset."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

import context_training as trainer
from cv_data import validate
from cv_protocol import DATASETS, FOLDS, SEEDS
from cv_evaluate import conditions
from data_integrity import atomic_json, digest, file_hash
from data_loader import load_or_create_splits

VERSION = 'single_recipe_context_study_v2'
ROOT = Path(__file__).resolve().parent
FILES = ('context_study.py', 'context_assessment.py', 'context_statistics.py',
         'cv_evaluate.py', 'cv_report.py', 'quality_statistics.py',
         'model/context_net.py')


def job(task):
    if task not in range(1, 19):
        raise ValueError('Study array task must be 1-18.')
    i = task - 1
    return tuple(DATASETS)[i // 9], (i % 9) // 3 + 1, i % 3 + 1


def directory(args):
    return Path(args.runs) / args.dataset / f'f{args.fold}' / f's{args.seed}'


def control_directory(args):
    return Path(args.runs) / args.dataset / '_protocol' / f'f{args.fold}_s{args.seed}'


def study_spec():
    return {'version': VERSION, 'architecture': trainer.ARCHITECTURE,
            'context': dict(trainer.CONTEXT_SPEC), 'training': 'all parameters, random initialization',
            'recipe': 'paired_consistency_adamw',
            'folds': list(FOLDS), 'seeds': list(SEEDS), 'threshold': .5,
            'conditions': [list(x) for x in conditions()],
            'selection': 'mean_reference_low_validation_auc',
            'implementation': {name: file_hash(ROOT / name) for name in FILES}}


def manifests_for(args):
    """Validate the whole assessment design before starting any long training."""
    payloads, sources, groups, shared = {}, set(), set(), None
    for fold in FOLDS:
        path = Path(args.manifests) / args.dataset / f'fold{fold}.json'
        if not path.is_file():
            message = (' ORCHID needs a reviewed group map and grouping-evidence note; '
                       'candidate filename stems are not verified patient IDs.'
                       if args.dataset == 'orchid' else '')
            raise RuntimeError(f'Missing manifest: {path}.{message}')
        payload = json.loads(path.read_text(encoding='utf-8'))
        validate(payload)
        if payload['meta']['dataset'] != args.dataset or payload['meta']['fold'] != fold:
            raise ValueError('Manifest dataset/fold identity differs.')
        signature = digest({k: payload[k] for k in ('inventory', 'raw_groups', 'group_ids', 'exclusions')})
        signature += digest({k: payload['meta'][k] for k in ('grouping_evidence', 'split_seed')})
        if shared is not None and signature != shared:
            raise ValueError('Inventory/grouping differs between manifests.')
        shared = signature
        held_groups = {payload['group_ids'][p] for p in payload['test']}
        if sources.intersection(payload['test']) or groups.intersection(held_groups):
            raise ValueError('Outer test folds overlap by source or group.')
        sources.update(payload['test'])
        groups.update(held_groups)
        payloads[fold] = payload
    if sources != set(payloads[1]['group_ids']):
        raise ValueError('Outer folds do not cover every retained source exactly once.')
    return payloads


def config_for(args):
    config = trainer.make_config(args)
    # Only source/input settings come from CV-v1. Training uses the established paired
    # consistency recipe, including its early stopping and optimizer-state resume.
    config.checkpoint_path = str(directory(args) / 'best_model.pth')
    config.history_path = str(directory(args) / 'training_history.csv')
    config.out_dir = str(directory(args) / 'assessment')
    return config


def selected_device(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise RuntimeError('CUDA unavailable. Activate torch_env, or explicitly use --allow-cpu.')
    return device


def train(args):
    manifests_for(args)
    device = selected_device(args)
    config = config_for(args)
    splits, _, _, labels = load_or_create_splits(config)
    spec = study_spec()
    control = control_directory(args)
    with trainer.run_lock(control):
        path = control / 'study.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != spec:
                raise RuntimeError('Study implementation changed; use a new --runs directory.')
        else:
            if directory(args).exists() and any(directory(args).iterdir()):
                raise RuntimeError('Existing output has no study identity; use a new --runs directory.')
            atomic_json(path, spec)
        amp = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
        development = {k: splits[k] for k in ('train', 'val')}
        return trainer.fit_variant(config, development, labels, directory(args),
                                   'consistency', device, amp)


def verify_run(args, config=None, payload=None):
    """Verify completion, current code, recipe, data and fold without using test scores."""
    spec = json.loads((control_directory(args) / 'study.json').read_text(encoding='utf-8'))
    if spec != study_spec():
        raise RuntimeError('Study implementation changed since training.')
    record = trainer.check_completed(directory(args))
    saved = record['identity']
    config = config or config_for(args)
    expected = trainer.settings(config, 'consistency')
    # Inference may run on a CPU or use a different worker count; training resume
    # still requires its original runtime identity in context_training.fit_variant.
    actual = dict(saved['settings'])
    actual.pop('workers')
    expected.pop('workers')
    if actual != expected:
        raise RuntimeError('Completed run does not match the single consistency recipe.')
    for name, checksum in saved['implementation'].items():
        if file_hash(ROOT / name) != checksum:
            raise RuntimeError(f'Training implementation changed: {name}')
    if payload is not None:
        data = saved['data']
        if (data['manifest_sha256'] != digest(payload)
                or data['dataset_sha256'] != digest(payload['inventory'])):
            raise RuntimeError('Run uses a different manifest or source inventory.')
    if hasattr(config, 'data_provenance') and saved['data'] != config.data_provenance:
        raise RuntimeError('Run data provenance differs from verified sources.')
    return record, spec


def child_command(args, action, fold=None, seed=None):
    command = [sys.executable, '-u', str(ROOT / 'context_study.py'), action,
               '--dataset', args.dataset, '--runs', str(args.runs),
               '--manifests', str(args.manifests), '--workers', str(args.workers),
               '--bootstraps', str(args.bootstraps),
               '--benchmark-repeats', str(args.benchmark_repeats)]
    if action not in ('all', 'report'):
        command += ['--fold', str(fold or args.fold), '--seed', str(seed or args.seed)]
    if args.data_root:
        command += ['--data-root', args.data_root]
    if args.allow_cpu:
        command += ['--allow-cpu']
    return command


def run_all(args):
    manifests_for(args)
    selected_device(args)
    # Separate processes release GPU memory and isolate the CPU benchmark from
    # training's peak memory. A failure stops the sequence; rerun safely resumes.
    for fold in FOLDS:
        for seed in SEEDS:
            for action in ('train', 'evaluate'):
                print(f'\n{args.dataset}: {action}, fold {fold}, seed {seed}', flush=True)
                subprocess.run(child_command(args, action, fold, seed), check=True)
    subprocess.run(child_command(args, 'report'), check=True)
    # Predetermined checkpoint, never chosen from outer-test performance.
    subprocess.run(child_command(args, 'benchmark', 1, 1), check=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['all', 'train', 'evaluate', 'report', 'benchmark', 'show'])
    parser.add_argument('--dataset', choices=[*DATASETS, 'rahman'])
    parser.add_argument('--task', type=int, choices=range(1, 19))
    parser.add_argument('--fold', type=int, choices=FOLDS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--manifests', default='cv_manifests_v1')
    parser.add_argument('--runs', default='results_quality_v2/context')
    parser.add_argument('--data-root')
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--bootstraps', type=int, default=5000)
    parser.add_argument('--benchmark-repeats', type=int, default=100)
    args = parser.parse_args(argv)
    if args.task is not None:
        if any(x is not None for x in (args.dataset, args.fold, args.seed)):
            parser.error('Use --task OR dataset/fold/seed selectors.')
        if args.action in ('all', 'report'):
            parser.error('--task is for individual runs, not all/report.')
        args.dataset, args.fold, args.seed = job(args.task)
    else:
        if args.action in ('all', 'report') and (args.fold is not None or args.seed is not None):
            parser.error('all/report always include all three folds and all three seeds.')
        args.dataset = args.dataset or 'alexandria'
        args.fold, args.seed = args.fold or 1, args.seed or 1
    if args.workers < 0 or args.bootstraps < 2 or args.benchmark_repeats < 1:
        parser.error('workers >= 0, bootstraps >= 2, benchmark-repeats >= 1 are required.')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.action == 'show':
        print(json.dumps({'study': study_spec(), 'training': trainer.settings(config_for(args), 'consistency'),
                          'runs_per_dataset': 9, 'inference': 'one image, one model, no ensemble',
                          'output': str(directory(args))}, indent=2))
    elif args.action == 'all':
        run_all(args)
    elif args.action == 'train':
        train(args)
    elif args.action == 'report':
        from context_statistics import report
        report(args)
    else:
        from context_assessment import evaluate, benchmark
        (evaluate if args.action == 'evaluate' else benchmark)(args)


if __name__ == '__main__':
    main()
