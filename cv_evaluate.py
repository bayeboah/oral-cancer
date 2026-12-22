"""Resumable held-out CV evaluation with fixed, paired corruption realizations."""
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from cv_protocol import CONDITIONS, REALIZATIONS, VERSION
from data_integrity import atomic_json, atomic_output, file_hash, verify_checkpoint_provenance
from data_loader import (PathImageDataset, _loader, _spatial_ops, _tail,
                         build_quality_transform, load_or_create_splits, quality_streams)
from metrics import binary_metrics
from model import MultiStreamWaveletNet

METRICS = ('auc', 'auprc', 'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
           'f1', 'mcc', 'brier', 'nll', 'ece15', 'confident_error_rate')


def conditions():
    return [(name, r) for name in CONDITIONS
            for r in (range(1) if name == 'reference' else range(REALIZATIONS))]


def corruption_seed(config, condition, realization):
    if condition in ('reference', 'low') and realization == 0:
        return config.quality_eval_seed
    key = f'{VERSION}:{config.quality_eval_seed}:{condition}:{realization}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')


def transform(config, condition):
    import albumentations as A
    if condition in ('reference', 'low'):
        return build_quality_transform(config, 'high' if condition == 'reference' else 'low')
    settings = {
        'mild': ((75, 95), (3, 3), (.005, .015), .06, (2, 4, 2)),
        'moderate': ((45, 75), (3, 5), (.015, .04), .12, (5, 8, 5)),
        'severe': ((20, 45), (5, 9), (.04, .08), .25, (10, 20, 10)),
    }
    if condition in settings:
        jpeg, blur, noise, light, colour = settings[condition]
        ops = ([A.Downscale(scale_range=(.4, .6), p=1)] if condition == 'severe' else [])
        ops += [A.ImageCompression(quality_range=jpeg, p=1),
                A.GaussianBlur(blur_limit=blur, p=1), A.GaussNoise(std_range=noise, p=1),
                A.RandomBrightnessContrast(brightness_limit=light, contrast_limit=light, p=1),
                A.HueSaturationValue(hue_shift_limit=colour[0], sat_shift_limit=colour[1],
                                     val_shift_limit=colour[2], p=1)]
    else:
        ops = {
            'blur': [A.GaussianBlur(blur_limit=(5, 9), p=1)],
            'noise': [A.GaussNoise(std_range=(.04, .08), p=1)],
            'jpeg': [A.ImageCompression(quality_range=(20, 40), p=1)],
            'low_light': [A.RandomBrightnessContrast(brightness_limit=(-.35, -.20),
                                                     contrast_limit=(-.30, -.15), p=1)],
            'colour': [A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25,
                                            val_shift_limit=15, p=1)],
        }[condition]
    return quality_streams(A.Compose(_spatial_ops(config) + ops + _tail()), config, condition)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    started = time.monotonic()
    for batch, (inputs, labels) in enumerate(loader, 1):
        logits = model(inputs.to(device, non_blocking=True))
        probabilities.extend(torch.softmax(logits.float(), 1)[:, 1].cpu().tolist())
        targets.extend(labels.tolist())
        if batch % 50 == 0 or batch == len(loader):
            print(f'  batch {batch}/{len(loader)} ({time.monotonic() - started:.1f}s)', flush=True)
    return np.array(targets, dtype=int), np.array(probabilities)


def read_predictions(path, expected_paths=None, expected_labels=None, expected_groups=None):
    with open(path, newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    paths = [r['file'] for r in rows]
    labels = np.array([int(r['y_true']) for r in rows])
    probabilities = np.array([float(r['y_prob']) for r in rows])
    groups = [r['group'] for r in rows]
    if not rows or len(paths) != len(set(paths)) or not set(labels) <= {0, 1}:
        raise ValueError(f'Invalid prediction identities/labels: {path}')
    if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f'Invalid probabilities: {path}')
    if expected_paths is not None and paths != list(expected_paths):
        raise ValueError(f'Prediction source order differs: {path}')
    if expected_labels is not None and not np.array_equal(labels, expected_labels):
        raise ValueError(f'Prediction labels differ: {path}')
    if expected_groups is not None and groups != list(expected_groups):
        raise ValueError(f'Prediction grouping differs: {path}')
    return rows, labels, probabilities


def subgroup_metrics(paths, y, p, dataset):
    from data_loader import magnification_of
    if dataset in ('rahman', 'alexandria'):
        categories = ([Path(path).parent.name.split()[0].lower() for path in paths]
                      if dataset == 'alexandria' else [magnification_of(path) for path in paths])
        return {mag: binary_metrics(y[np.array(categories) == mag], p[np.array(categories) == mag])
                for mag in sorted(set(categories))}
    result = {}
    for grade in ('wdoscc', 'mdoscc', 'pdoscc'):
        selected = np.array([Path(path).name.startswith(grade + '_') for path in paths])
        if selected.any():
            result[grade] = {'n_OSCC': int(selected.sum()), 'sensitivity': float(np.mean(p[selected] >= .5))}
    return result


def make_plots(directory, entries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
    from sklearn.calibration import calibration_curve
    names = ('reference', 'low', 'mild', 'moderate', 'severe')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in names:
        key = f'{name}_r0'
        _, y, p = read_predictions(directory / entries[key]['file'])
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy='uniform')
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
        axes[2].plot(predicted, observed, marker='.', label=name)
        matrix = confusion_matrix(y, p >= .5, labels=[0, 1])
        atomic_json(directory / f'confusion_{name}_r0.json', matrix.tolist())
    for ax, title, xlabel, ylabel in zip(axes, ('ROC', 'Precision-recall', 'Reliability'),
                                        ('False-positive rate', 'Recall', 'Mean predicted probability'),
                                        ('True-positive rate', 'Precision', 'Observed OSCC fraction')):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=8)
    axes[2].plot([0, 1], [0, 1], '--', color='grey')
    fig.suptitle('Descriptive curves: realization 0 (other realizations reported separately)')
    fig.tight_layout()
    fig.savefig(directory / 'evaluation_curves.png', dpi=160)
    plt.close(fig)


def load_model(config, device):
    checkpoint = torch.load(config.checkpoint_path, map_location='cpu', weights_only=False)
    verify_checkpoint_provenance(checkpoint, config)
    if checkpoint.get('validation_quality_aggregation') != 'mean':
        raise ValueError('CV checkpoint must be selected on mean reference/low validation AUC.')
    model = MultiStreamWaveletNet(in_channels=config.in_channels, num_classes=config.num_classes,
                                  embed_dim=config.embed_dim, dropout=config.dropout).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval(), checkpoint


def evaluate(config):
    splits, _, _, label_of = load_or_create_splits(config)
    if not Path(config.checkpoint_path + '.done').is_file():
        raise RuntimeError('Training completion marker missing; finish training before outer-test evaluation.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_model(config, device)
    paths = splits['test']
    labels = [label_of[p] for p in paths]
    groups = [config.source_group_ids[p] for p in paths]
    directory = Path(config.out_dir) / 'cv_evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    record_path = directory / 'evaluation.json'
    identity = {'checkpoint_sha256': file_hash(config.checkpoint_path),
                'provenance': checkpoint['provenance'], 'conditions': [list(x) for x in conditions()]}
    record = {'identity': identity, 'complete': False, 'entries': {}, 'subgroup_metrics': {},
              'environment': {'torch': torch.__version__, 'device': str(device), 'platform': platform.platform()}}
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if record['identity'] != identity:
            raise RuntimeError('Evaluation identity changed; use a new versioned run directory.')
    record['complete'] = False
    atomic_json(record_path, record)
    for condition, realization in conditions():
        key = f'{condition}_r{realization}'
        path = directory / f'predictions_{key}.csv'
        if key in record['entries']:
            if file_hash(path) != record['entries'][key]['sha256']:
                raise ValueError(f'Saved prediction file changed: {path}')
            _, y, probabilities = read_predictions(path, paths, labels, groups)
            print(f'Reusing completed {key}', flush=True)
        else:
            print(f'Evaluating {key}: {len(paths)} original sources', flush=True)
            dataset = PathImageDataset(config.train_data_path, paths, labels, transform(config, condition),
                                       fixed_seed=corruption_seed(config, condition, realization))
            y, probabilities = predict(model, _loader(dataset, config, False), device)
            if not np.array_equal(y, labels):
                raise ValueError('Inference labels do not match the manifest.')
            with atomic_output(path, newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                writer.writerows(zip(paths, y.tolist(), probabilities.tolist(), groups))
            read_predictions(path, paths, labels, groups)
        record['entries'][key] = {'condition': condition, 'realization': realization,
                                  'file': path.name, 'sha256': file_hash(path),
                                  'metrics': binary_metrics(y, probabilities)}
        record['subgroup_metrics'][key] = subgroup_metrics(paths, y, probabilities, config.cv_dataset)
        atomic_json(record_path, record)
    record['condition_means'] = {
        name: {metric: float(np.mean([item['metrics'][metric] for item in record['entries'].values()
                                     if item['condition'] == name])) for metric in METRICS}
        for name in CONDITIONS}
    make_plots(directory, record['entries'])
    record['complete'] = True
    record['uncertainty'] = 'Use cv_report.py; repeats and seeds are not independent samples.'
    atomic_json(record_path, record)
    print(f'Completed all conditions: {record_path}', flush=True)


def benchmark(config, repeats=100, threads=1):
    """CPU, batch-one, fp32 timing, including a separate decode/preprocess path."""
    if repeats < 1 or threads < 1:
        raise ValueError('repeats and threads must be positive')
    if not Path(config.checkpoint_path + '.done').is_file():
        raise RuntimeError('Training must finish before benchmarking its selected checkpoint.')
    torch.set_num_threads(threads)
    splits, _, _, labels = load_or_create_splits(config)
    model, _ = load_model(config, torch.device('cpu'))
    paths = splits['val'][:min(20, len(splits['val']))]
    dataset = PathImageDataset(config.train_data_path, paths, [labels[p] for p in paths],
                               transform(config, 'reference'))
    example = dataset[0][0].unsqueeze(0)
    timings, pipeline = [], []
    with torch.inference_mode():
        for _ in range(10):
            model(example)
        for i in range(repeats):
            t = time.perf_counter()
            model(example)
            timings.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            model(dataset[i % len(dataset)][0].unsqueeze(0))
            pipeline.append((time.perf_counter() - t) * 1000)
    peak = None
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = usage if platform.system() == 'Darwin' else usage * 1024
    except ImportError:
        pass
    # Module aliases can expose the same tensor more than once in state_dict.
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                for tensor in model.state_dict().values()}
    result = {'device': platform.processor(), 'platform': platform.platform(), 'torch': torch.__version__,
              'threads': threads, 'batch_size': 1, 'precision': 'fp32', 'timed_repetitions': repeats,
              'parameters': sum(p.numel() for p in model.parameters()),
              'state_tensor_bytes': sum(storages.values()),
              'training_checkpoint_bytes': Path(config.checkpoint_path).stat().st_size,
              'peak_process_rss_bytes': peak,
              'peak_memory_scope': 'whole process including imports and source audit; not model-only',
              'forward_ms': {'median': float(np.median(timings)), 'p95': float(np.percentile(timings, 95))},
              'decode_preprocess_forward_ms': {'median': float(np.median(pipeline)),
                                               'p95': float(np.percentile(pipeline, 95))},
              'note': 'Warm filesystem cache possible. Run on the actual target device; no deployment equivalence claimed.'}
    atomic_json(Path(config.out_dir) / 'cpu_benchmark.json', result)
    print(json.dumps(result, indent=2))
