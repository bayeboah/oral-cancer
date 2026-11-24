"""Held-out single-model robustness assessment and batch-one CPU benchmark."""
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from cv_evaluate import (METRICS, conditions, corruption_seed, transform, predict,
                         read_predictions, subgroup_metrics, make_plots)
from cv_protocol import CONDITIONS
from data_integrity import atomic_json, atomic_output, digest, file_hash
from data_loader import PathImageDataset, _loader, load_or_create_splits
from metrics import binary_metrics
from model.context_net import MultiStreamWaveletNetContext as MultiStreamWaveletNet
from model.context_net import ARCHITECTURE, CONTEXT_SPEC
from context_training import run_lock, save_torch
from context_study import (config_for, directory, control_directory, manifests_for,
                           selected_device, verify_run)


def load_selected(args, config, device, payload):
    completed, study = verify_run(args, config, payload)
    checkpoint = torch.load(config.checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint['provenance'] != completed['identity']
            or checkpoint['epoch'] != completed['best_epoch']
            or checkpoint.get('validation_quality_aggregation') != 'mean'):
        raise RuntimeError('Checkpoint identity/selection differs from completed training.')
    model = MultiStreamWaveletNet(in_channels=3, num_classes=2, embed_dim=128, dropout=.2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval(), checkpoint, completed, study


def evaluation_identity(args, completed, study):
    return {'study': study, 'training_identity': completed['identity'],
            'training_completion_sha256': file_hash(directory(args) / 'completed.json'),
            'checkpoint_sha256': file_hash(directory(args) / 'best_model.pth'),
            'conditions': [list(x) for x in conditions()], 'threshold': .5,
            'precision': 'fp32'}


def training_plot(run_directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (run_directory / 'training_history.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    epoch = [int(row['epoch']) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, keys, title in zip(axes,
                              [('train_ce', 'val_high_loss', 'val_low_loss'),
                               ('val_high_auc', 'val_low_auc', 'val_auc'),
                               ('val_high_brier', 'val_low_brier')],
                              ('Cross-entropy (training is resampled)', 'Validation AUC', 'Validation Brier')):
        for key in keys:
            ax.plot(epoch, [float(row[key]) for row in rows], label=key)
        ax.set(title=title, xlabel='Epoch')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_directory / 'assessment' / 'training_curves.png', dpi=160)
    plt.close(fig)


def evaluate(args):
    payload = manifests_for(args)[args.fold]
    device = selected_device(args)
    config = config_for(args)
    splits, _, _, label_of = load_or_create_splits(config)
    with run_lock(control_directory(args)):
        model, _, completed, study = load_selected(args, config, device, payload)
        paths = splits['test']
        labels = [label_of[p] for p in paths]
        groups = [config.source_group_ids[p] for p in paths]
        out = directory(args) / 'assessment'
        out.mkdir(parents=True, exist_ok=True)
        record_path = out / 'evaluation.json'
        identity = evaluation_identity(args, completed, study)
        record = {'identity': identity, 'complete': False, 'entries': {}, 'subgroup_metrics': {},
                  'environment': {'torch': torch.__version__, 'device': str(device),
                                  'platform': platform.platform()},
                  'grouping_evidence': payload['meta']['grouping_evidence']}
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding='utf-8'))
            if record['identity'] != identity:
                raise RuntimeError('Evaluation identity changed; use a new run root.')
            if not set(record['entries']) <= {f'{c}_r{r}' for c, r in conditions()}:
                raise ValueError('Unexpected saved evaluation condition.')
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
                print(f'Reusing {key}', flush=True)
            else:
                print(f'Evaluating {key}: {len(paths)} held-out sources', flush=True)
                dataset = PathImageDataset(config.train_data_path, paths, labels,
                                           transform(config, condition),
                                           fixed_seed=corruption_seed(config, condition, realization))
                y, p = predict(model, _loader(dataset, config, False), device)
                if not np.array_equal(y, labels):
                    raise ValueError('Prediction labels/order differ from the test manifest.')
                with atomic_output(path, newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['file', 'y_true', 'y_prob', 'group'])
                    writer.writerows(zip(paths, y.tolist(), p.tolist(), groups))
                read_predictions(path, paths, labels, groups)
            record['entries'][key] = {'condition': condition, 'realization': realization,
                                      'file': path.name, 'sha256': file_hash(path),
                                      'metrics': binary_metrics(y, p)}
            record['subgroup_metrics'][key] = subgroup_metrics(paths, y, p, args.dataset)
            atomic_json(record_path, record)
        record['condition_means'] = {
            condition: {metric: float(np.mean([entry['metrics'][metric]
                                               for entry in record['entries'].values()
                                               if entry['condition'] == condition]))
                        for metric in METRICS} for condition in CONDITIONS}
        make_plots(out, record['entries'])
        training_plot(directory(args))
        record['complete'] = True
        record['uncertainty'] = 'Use context_study.py report; views/seeds are not independent samples.'
        atomic_json(record_path, record)
        print(f'Evaluation complete: {record_path}', flush=True)
        return record


def peak_rss():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if platform.system() == 'Darwin' else value * 1024)
    except ImportError:
        try:
            import psutil
            info = psutil.Process().memory_info()
            return getattr(info, 'peak_wset', None)
        except ImportError:
            return None


def benchmark(args):
    payload = manifests_for(args)[args.fold]
    config = config_for(args)
    torch.set_num_threads(1)
    splits, _, _, labels = load_or_create_splits(config)
    with run_lock(control_directory(args)):
        model, checkpoint, completed, study = load_selected(args, config, torch.device('cpu'), payload)
        paths = splits['val'][:20]
        dataset = PathImageDataset(config.train_data_path, paths, [labels[p] for p in paths],
                                   transform(config, 'reference'))
        example = dataset[0][0].unsqueeze(0)
        forward, pipeline = [], []
        with torch.inference_mode():
            for _ in range(10):
                model(example)
            for i in range(args.benchmark_repeats):
                start = time.perf_counter()
                model(example)
                forward.append((time.perf_counter() - start) * 1000)
                start = time.perf_counter()
                model(dataset[i % len(dataset)][0].unsqueeze(0))
                pipeline.append((time.perf_counter() - start) * 1000)
        out = directory(args) / 'assessment'
        out.mkdir(parents=True, exist_ok=True)
        export = out / 'inference_model.pth'
        save_torch(export, {'model_state_dict': checkpoint['model_state_dict'],
                            'architecture': ARCHITECTURE, 'context': dict(CONTEXT_SPEC),
                            'model_import': 'model.context_net.MultiStreamWaveletNetContext', 'embed_dim': 128,
                            'class_names': ['Normal', 'OSCC'], 'pos_idx': 1,
                            'input': {'colour': 'RGB', 'size': [256, 256], 'interpolation': 'area',
                                      'mean': [.5] * 3, 'std': [.5] * 3},
                            'threshold': .5, 'study_digest': digest(study),
                            'source_checkpoint_sha256': file_hash(config.checkpoint_path)})
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in model.state_dict().values()}
        result = {'identity': evaluation_identity(args, completed, study),
                  'device': platform.processor(), 'platform': platform.platform(),
                  'torch': torch.__version__, 'threads': 1, 'batch_size': 1, 'precision': 'fp32',
                  'timed_repetitions': args.benchmark_repeats, 'warmup_repetitions': 10,
                  'parameters': sum(p.numel() for p in model.parameters()),
                  'state_tensor_bytes': sum(storages.values()),
                  'inference_file_bytes': export.stat().st_size,
                  'inference_file_sha256': file_hash(export),
                  'peak_process_rss_bytes': peak_rss(),
                  'peak_memory_scope': 'Whole process including imports/source audit, not model-only.',
                  'forward_ms': {'median': float(np.median(forward)), 'p95': float(np.percentile(forward, 95))},
                  'decode_preprocess_forward_ms': {'median': float(np.median(pipeline)),
                                                   'p95': float(np.percentile(pipeline, 95))},
                  'note': 'Warm filesystem cache possible. Representative checkpoint, not a test-selected winner. '
                          'Run on intended hardware; synthetic robustness is not real-device validation.'}
        atomic_json(out / 'cpu_benchmark.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return result
