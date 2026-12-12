"""Validation-only mixed-quality/consistency pilot. No outer-test inference API."""
import argparse
from contextlib import contextmanager
import copy
import csv
import json
import math
import os
from pathlib import Path
import platform

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import albumentations as A
import cv2
import numpy as np
import PIL
import sklearn
import torch

from config import get_config
from cv_protocol import DATASETS, arguments
from data_integrity import atomic_json, atomic_output, digest, file_hash
from data_loader import load_or_create_splits, get_internal_loader
from metrics import binary_metrics
from model import MultiStreamWaveletNet
from quality_pairing import epoch_seed, pair_loader, pair_objective
from train import set_seed, run_validation

VERSION = 'quality_consistency_pilot_v1'
MAX_EPOCHS, PATIENCE, PAIRS_PER_BATCH = 150, 20, 8
COEFFICIENTS = {'baseline': 0.0, 'consistency': 0.1}
METRICS = ('auc', 'auprc', 'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
           'f1', 'mcc', 'brier', 'nll', 'ece15', 'confident_error_rate')
ARTIFACTS = ('best_model.pth', 'best_validation.json', 'training_history.csv',
             'validation_high.csv', 'validation_low.csv', 'training_run.json')


def make_config(args):
    # Reuse ONLY the frozen source/input configuration, not CV-v1 training or provenance.
    argv = arguments(args.dataset, args.fold, 'mixed', args.seed,
                     args.manifests, args.runs, args.workers)
    if args.data_root:
        argv.append('--train_data_path=' + args.data_root)
    return get_config(argv)


def directory_for(args, variant):
    return Path(args.runs) / args.dataset / f'f{args.fold}' / f's{args.seed}' / variant


def settings(config, variant):
    return dict(version=VERSION, dataset=config.cv_dataset, fold=config.cv_fold, seed=config.seed,
                variant=variant, consistency_coefficient=COEFFICIENTS[variant],
                max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=0.0,
                selection='mean_reference_low_validation_auc', early_stopping=True,
                pairs_per_batch=PAIRS_PER_BATCH, images_per_pair=2,
                samples_per_epoch='N source pairs = 2N image views',
                sampling='equal class then group within class then source, with replacement',
                optimizer='adamw', learning_rate=3e-4, weight_decay=1e-4,
                cosine_horizon=MAX_EPOCHS, min_lr=3e-6, class_weighting='none', label_smoothing=0,
                image_size=256, interpolation='area', embed_dim=128, dropout=.2,
                quality_profile='scanner_simulation_v1', geometry='shared flips and right-angle rotation',
                validation_seed=config.quality_eval_seed, workers=config.num_workers,
                evaluation_scope='inner_validation_only', device_precision='bf16_if_supported_else_fp32')


def identity(config, variant, device, amp_dtype):
    root = Path(__file__).resolve().parent
    files = ('quality_pilot.py', 'quality_pairing.py', 'config.py', 'cv_protocol.py',
             'cv_data.py', 'data_loader.py', 'data_integrity.py', 'train.py', 'metrics.py',
             'spatial_protocol.py', 'detail_protocol.py', 'model/__init__.py', 'model/MBC.py')
    return {'settings': settings(config, variant), 'data': config.data_provenance,
            'implementation': {p: file_hash(root / p) for p in files},
            'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                            'numpy': np.__version__, 'albumentations': A.__version__,
                            'opencv': cv2.__version__, 'pillow': PIL.__version__,
                            'sklearn': sklearn.__version__, 'device': str(device),
                            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                            'amp_dtype': str(amp_dtype)}}


@contextmanager
def run_lock(directory):
    """OS-held lock releases on exit/crash; the harmless file can remain on disk."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another process holds this run: {directory}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def save_torch(path, value):
    with atomic_output(path, 'wb') as stream:
        torch.save(value, stream)


def save_history(directory, history):
    if history:
        with atomic_output(directory / 'training_history.csv', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def save_best(directory, state, run_identity):
    if state['best_state'] is not None:
        save_torch(directory / 'best_model.pth', {
            'model_state_dict': state['best_state'], 'epoch': state['best_epoch'],
            'class_names': ['Normal', 'OSCC'], 'pos_idx': 1,
            'provenance': run_identity, 'validation_quality_aggregation': 'mean',
            'best_score': state['best_score'], 'val_quality_metrics': state['best_metrics']})


def check_completed(directory, expected_identity=None):
    record = json.loads((directory / 'completed.json').read_text(encoding='utf-8'))
    if set(record.get('artifacts', {})) != set(ARTIFACTS):
        raise RuntimeError('Pilot completion record is missing required artifacts.')
    if expected_identity is not None and record['identity'] != expected_identity:
        raise RuntimeError('Completed pilot identity changed; use a new run root.')
    for name, checksum in record['artifacts'].items():
        if Path(name).name != name or file_hash(directory / name) != checksum:
            raise RuntimeError(f'Completed pilot artifact changed: {name}')
    return record


def fit_variant(config, splits, label_of, directory, variant, device, amp_dtype):
    run_identity = identity(config, variant, device, amp_dtype)
    with run_lock(directory):
        if (directory / 'completed.json').exists():
            print(f'Reusing completed {variant}: {directory}', flush=True)
            return check_completed(directory, run_identity)
        run_path = directory / 'training_run.json'
        if run_path.exists():
            if json.loads(run_path.read_text(encoding='utf-8'))['identity'] != run_identity:
                raise RuntimeError('Resume requires the same implementation, settings, data and environment.')
        elif any(p.name != '.run.lock' for p in directory.iterdir()):
            raise RuntimeError(f'Unrecognized existing output at {directory}; use a new run root.')
        atomic_json(run_path, {'identity': run_identity, 'train_sources': len(splits['train']),
                              'validation_sources': len(splits['val']),
                              'steps_per_epoch': math.ceil(len(splits['train']) / PAIRS_PER_BATCH)})
        set_seed(config.seed)
        model = MultiStreamWaveletNet(in_channels=3, embed_dim=128, num_classes=2, dropout=.2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=3e-6)
        state = dict(epoch=0, history=[], best_score=-float('inf'), best_epoch=0,
                     best_state=None, best_metrics=None, bad_epochs=0)
        resume_path = directory / 'last_state.pth'
        if resume_path.exists():
            state = torch.load(resume_path, map_location='cpu', weights_only=False)
            if state['identity'] != run_identity:
                raise RuntimeError('Resume checkpoint identity differs.')
            model.load_state_dict(state['model_state_dict'], strict=True)
            optimizer.load_state_dict(state['optimizer_state_dict'])
            scheduler.load_state_dict(state['scheduler_state_dict'])
            # last_state is the atomic epoch commit; repair companion files after interruption.
            save_history(directory, state['history'])
            save_best(directory, state, run_identity)
            print(f'Resuming {variant} after completed epoch {state["epoch"]}.', flush=True)

        val_loaders = {q: get_internal_loader(config, 'val', quality=q)[0] for q in ('high', 'low')}
        criterion, weights = torch.nn.CrossEntropyLoss(), torch.ones(2, device=device)
        labels = [label_of[p] for p in splits['train']]
        coefficient = COEFFICIENTS[variant]
        print(f'{variant}: CE + {coefficient:g} * JSD; {PAIRS_PER_BATCH} pairs/batch; '
              f'max {MAX_EPOCHS} epochs, patience {PATIENCE}; {device}, autocast={amp_dtype}.', flush=True)
        for epoch in range(state['epoch'] + 1, MAX_EPOCHS + 1):
            if state['bad_epochs'] >= PATIENCE:
                break
            seed = epoch_seed(config.seed, epoch)
            set_seed(seed)
            loader = pair_loader(config, splits['train'], labels, seed, PAIRS_PER_BATCH)
            model.train()
            sums, count, all_y, all_p = np.zeros(3), 0, [], []
            for views, targets in loader:
                views, targets = views.to(device), targets.to(device).long()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    outputs = model(views.flatten(0, 1)).reshape(len(targets), 2, 2)
                    loss, ce, js = pair_objective(outputs, targets, coefficient)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss; last committed epoch remains resumable.')
                loss.backward()
                optimizer.step()
                sums += np.array([loss.item(), ce.item(), js.item()]) * len(targets)
                count += len(targets)
                all_y.extend(targets.repeat_interleave(2).cpu().tolist())
                all_p.extend(outputs.detach().float().softmax(-1)[..., 1].flatten().cpu().tolist())
            tr = binary_metrics(all_y, all_p)
            quality, val_losses = {}, {}
            for q, loader in val_loaders.items():
                val_losses[q], y, p = run_validation(model, loader, criterion, device, weights, 1, amp_dtype)
                quality[q] = binary_metrics(y, p)
            score = (quality['high']['auc'] + quality['low']['auc']) / 2
            if not np.isfinite(score):
                raise RuntimeError('Nonfinite validation AUC; cannot select a checkpoint.')
            scheduler.step()
            row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
                   'train_loss': float(sums[0] / count), 'train_ce': float(sums[1] / count),
                   'train_js': float(sums[2] / count), 'consistency_coefficient': coefficient,
                   'train_pairs': count, 'optimizer_steps': math.ceil(count / PAIRS_PER_BATCH),
                   **{f'train_{k}': tr[k] for k in METRICS},
                   'val_loss': (val_losses['high'] + val_losses['low']) / 2,
                   **{f'val_{q}_loss': value for q, value in val_losses.items()},
                   **{f'val_{q}_{k}': quality[q][k] for q in quality for k in METRICS},
                   **{f'val_{k}': (quality['high'][k] + quality['low'][k]) / 2 for k in METRICS}}
            improved = score > state['best_score']
            state['bad_epochs'] = 0 if improved else state['bad_epochs'] + 1
            if improved:
                state.update(best_score=score, best_epoch=epoch, best_metrics=quality,
                             best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            state['history'].append(row)
            state.update(epoch=epoch, identity=run_identity,
                         model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scheduler_state_dict=scheduler.state_dict())
            # Commit this epoch before updating secondary files. An interrupted epoch is repeated.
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
        for q, loader in val_loaders.items():
            _, y, p = run_validation(model, loader, criterion, device, weights, 1, amp_dtype)
            if not np.array_equal(y, [label_of[name] for name in paths]):
                raise RuntimeError('Validation export order/labels changed.')
            final_metrics[q] = binary_metrics(y, p)
            with atomic_output(directory / f'validation_{q}.csv', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                writer.writerows((name, int(label), float(prob), config.source_group_ids[name])
                                 for name, label, prob in zip(paths, y, p))
        best = {'epoch': state['best_epoch'], 'selection_score': state['best_score'],
                'checkpoint_validation_metrics': state['best_metrics'],
                'recomputed_validation_metrics': final_metrics}
        atomic_json(directory / 'best_validation.json', best)
        completed = {'identity': run_identity, 'best_epoch': state['best_epoch'],
                     'epochs_completed': state['epoch'],
                     'optimizer_steps': sum(r['optimizer_steps'] for r in state['history']),
                     'stop_reason': 'patience' if state['bad_epochs'] >= PATIENCE else 'max_epochs',
                     'artifacts': {name: file_hash(directory / name) for name in ARTIFACTS}}
        atomic_json(directory / 'completed.json', completed)
        print(f'Completed {variant}; selected epoch {state["best_epoch"]}. Outer test was not evaluated.', flush=True)
        return completed


def report(args):
    records, values = {}, {}
    for variant in COEFFICIENTS:
        directory = directory_for(args, variant)
        records[variant] = check_completed(directory)
        values[variant] = json.loads((directory / 'best_validation.json').read_text(encoding='utf-8'))
        setting = records[variant]['identity']['settings']
        if any(setting[k] != v for k, v in dict(version=VERSION, dataset=args.dataset,
                                              fold=args.fold, seed=args.seed, variant=variant,
                                              consistency_coefficient=COEFFICIENTS[variant]).items()):
            raise RuntimeError('Unexpected pilot identity.')
    matched = []
    for record in records.values():
        ident = copy.deepcopy(record['identity'])
        for key in ('variant', 'consistency_coefficient'):
            ident['settings'].pop(key)
        matched.append(ident)
    if matched[0] != matched[1]:
        raise RuntimeError('Pilot comparison requires matched settings, source splits and implementation.')
    delta = {q: {k: values['consistency']['recomputed_validation_metrics'][q][k]
                    - values['baseline']['recomputed_validation_metrics'][q][k] for k in METRICS}
             for q in ('high', 'low')}
    result = {'protocol': VERSION, 'scope': 'exploratory_inner_validation_only',
              'runs': records, 'best_validation': values, 'consistency_minus_baseline': delta,
              'limitation': 'Selected on these validation data; no unbiased test estimate or significance claim.'}
    parent = directory_for(args, 'baseline').parent
    atomic_json(parent / 'pilot_comparison.json', result)
    lines = ['# Validation-only quality consistency pilot', '',
             'Selected on these validation data. Differences are exploratory, not test results.', '',
             '| Variant | Epochs / best | Reference AUC | Low AUC | Mean AUC | Reference Brier | Low Brier |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for variant, value in values.items():
        high, low = (value['recomputed_validation_metrics'][q] for q in ('high', 'low'))
        lines.append(f'| {variant} | {records[variant]["epochs_completed"]} / {value["epoch"]} | '
                     f'{high["auc"]:.4f} | {low["auc"]:.4f} | {(high["auc"] + low["auc"])/2:.4f} | '
                     f'{high["brier"]:.4f} | {low["brier"]:.4f} |')
    lines += ['', 'Positive AUC differences favor consistency; negative Brier differences favor consistency.',
              'Report both quality conditions and repeat on further seeds before drawing a strong conclusion.',
              'Early stopping may give different realized training budgets; counts are retained in JSON.']
    with atomic_output(parent / 'pilot_comparison.md', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'report', 'show'])
    parser.add_argument('--dataset', choices=DATASETS, default='alexandria')
    parser.add_argument('--variant', choices=['both', *COEFFICIENTS], default='both')
    parser.add_argument('--fold', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--seed', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--manifests', default='cv_manifests_v1')
    parser.add_argument('--runs', default='quality_pilot_runs_v1')
    parser.add_argument('--data-root')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error('--workers must be nonnegative.')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.action == 'report':
        report(args)
        return
    config = make_config(args)
    variants = list(COEFFICIENTS) if args.variant == 'both' else [args.variant]
    if args.action == 'show':
        print(json.dumps({v: settings(config, v) for v in variants}, indent=2))
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise RuntimeError('CUDA unavailable. Activate torch_env or explicitly pass --allow-cpu.')
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    print('Verifying source hashes and fixed split; this can take several minutes.', flush=True)
    splits, _, _, label_of = load_or_create_splits(config)
    # Drop outer-test membership from the objects passed to all training/export code.
    development = {k: splits[k] for k in ('train', 'val')}
    for variant in variants:
        fit_variant(config, development, label_of, directory_for(args, variant), variant, device, amp_dtype)
    if all((directory_for(args, v) / 'completed.json').exists() for v in COEFFICIENTS):
        report(args)


if __name__ == '__main__':
    main()
