"""Paired, group-aware summaries of a COMPLETE CV experiment, never seed ensembles."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv_protocol import ARMS, FOLDS, SEEDS, CONDITIONS, VERSION
from cv_data import validate
from cv_evaluate import METRICS, conditions, read_predictions
from data_integrity import atomic_json, atomic_output, digest, file_hash
from metrics import binary_metrics

STAT_METRICS = ('auc', 'auprc', 'balanced_accuracy', 'sensitivity', 'specificity', 'brier')


def weighted_statistics(y, p, weights):
    """Vectorized bootstrap statistics, with exact tie handling for ROC AUC/AP."""
    y, p, weights = np.asarray(y), np.asarray(p), np.asarray(weights, dtype=float)
    positive = weights * y
    negative = weights * (1 - y)
    npos, nneg = positive.sum(1), negative.sum(1)
    if np.any(npos == 0) or np.any(nneg == 0):
        raise ValueError('Bootstrap draw lost a class.')
    prediction = p >= .5
    sensitivity = (positive * prediction).sum(1) / npos
    specificity = (negative * ~prediction).sum(1) / nneg
    order = np.argsort(p, kind='stable')
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(p[order]))]
    pos = np.add.reduceat(positive[:, order], starts, axis=1)
    neg = np.add.reduceat(negative[:, order], starts, axis=1)
    auc = (pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(1) / (npos * nneg)
    cp, cn = np.cumsum(pos[:, ::-1], axis=1), np.cumsum(neg[:, ::-1], axis=1)
    precision = np.divide(cp, cp + cn, out=np.zeros_like(cp), where=(cp + cn) > 0)
    ap = (pos[:, ::-1] * precision).sum(1) / npos
    brier = (weights * (p - y) ** 2).sum(1) / weights.sum(1)
    return np.column_stack((auc, ap, (sensitivity + specificity) / 2,
                            sensitivity, specificity, brier))


def group_draws(y, groups, n_boot, rng):
    """Keep mixed-class groups intact; stratify by their class-presence signature."""
    unique, inverse = np.unique(groups, return_inverse=True)
    strata = defaultdict(list)
    for index in range(len(unique)):
        strata[tuple(sorted(set(np.asarray(y)[inverse == index])))].append(index)
    counts = np.zeros((n_boot, len(unique)), dtype=np.int32)
    for members in strata.values():
        counts[:, members] = rng.multinomial(len(members), np.ones(len(members)) / len(members), n_boot)
    return counts, inverse


def load_experiment(runs, manifests, dataset):
    all_folds, seen_paths, seen_groups = {}, set(), set()
    shared_settings, inventory_hash, grouping_hash = None, None, None
    expected_keys = {f'{c}_r{r}' for c, r in conditions()}
    for fold in FOLDS:
        payload = json.loads((manifests / dataset / f'fold{fold}.json').read_text(encoding='utf-8'))
        validate(payload)
        if payload['meta']['fold'] != fold or payload['meta']['dataset'] != dataset:
            raise ValueError('Unexpected fold manifest identity.')
        paths = payload['test']
        groups = [payload['group_ids'][p] for p in paths]
        y = np.array([int(payload['inventory'][p]['label'] == 'OSCC') for p in paths])
        if seen_paths.intersection(paths) or seen_groups.intersection(groups):
            raise ValueError('Outer test folds overlap by source or group.')
        seen_paths.update(paths)
        seen_groups.update(groups)
        probabilities = {}
        for arm in ARMS:
            for seed in SEEDS:
                directory = runs / dataset / arm / f'f{fold}' / f's{seed}' / 'results' / 'cv_evaluation'
                record = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
                if not record.get('complete') or set(record['entries']) != expected_keys:
                    raise ValueError(f'Incomplete evaluation: {directory}')
                provenance = record['identity']['provenance']
                spec = provenance['shared_cv']
                if any(spec[k] != v for k, v in dict(version=VERSION, dataset=dataset,
                                                     fold=fold, arm=arm, seed=seed).items()):
                    raise ValueError(f'Run identity mismatch: {directory}')
                if provenance['data']['manifest_sha256'] != digest(payload):
                    raise ValueError('Evaluation uses a different manifest.')
                current_inventory = digest(payload['inventory'])
                if provenance['data']['dataset_sha256'] != current_inventory:
                    raise ValueError('Evaluation dataset provenance mismatch.')
                settings = {k: v for k, v in spec.items() if k not in ('fold', 'arm', 'seed')}
                current_grouping = digest({'raw': payload['raw_groups'], 'linked': payload['group_ids'],
                                           'evidence': payload['meta']['grouping_evidence'],
                                           'split_seed': payload['meta']['split_seed']})
                if shared_settings is None:
                    shared_settings, inventory_hash, grouping_hash = settings, current_inventory, current_grouping
                if (shared_settings != settings or inventory_hash != current_inventory
                        or grouping_hash != current_grouping):
                    raise ValueError('Protocol, implementation, grouping or dataset changed between runs.')
                if record['identity']['conditions'] != [list(x) for x in conditions()]:
                    raise ValueError('Evaluation condition schedule changed.')
                for condition, repeat in conditions():
                    key = f'{condition}_r{repeat}'
                    entry = record['entries'][key]
                    path = directory / entry['file']
                    if path.name != entry['file'] or file_hash(path) != entry['sha256']:
                        raise ValueError('Prediction filename/hash mismatch.')
                    _, _, p = read_predictions(path, paths, y, groups)
                    probabilities[(arm, seed, condition, repeat)] = p
        all_folds[fold] = dict(paths=paths, groups=groups, y=y, p=probabilities)
    if seen_paths != set(payload['group_ids']):
        raise ValueError('OOF predictions do not cover every retained source exactly once.')
    return all_folds


def summarize(folds, selected_conditions, n_boot=5000, seed=2026):
    if n_boot < 2:
        raise ValueError('At least two bootstrap replicates required.')
    point = np.zeros((len(ARMS), len(selected_conditions), len(STAT_METRICS)))
    draws = np.zeros((len(ARMS), len(selected_conditions), n_boot, len(STAT_METRICS)))
    detailed = []
    rng = np.random.default_rng(seed)
    for fold, data in folds.items():
        counts, inverse = group_draws(data['y'], data['groups'], n_boot, rng)
        for ai, arm in enumerate(ARMS):
            for ci, condition in enumerate(selected_conditions):
                keys = [k for k in data['p'] if k[0] == arm and k[2] == condition]
                if not keys:
                    raise ValueError('Missing paired condition.')
                factor = 1 / (len(folds) * len(keys))
                for key in keys:
                    p = data['p'][key]
                    m = binary_metrics(data['y'], p)
                    detailed.append(dict(fold=fold, arm=arm, seed=key[1], condition=condition,
                                         realization=key[3], n_sources=len(p), **{k: m[k] for k in METRICS}))
                    point[ai, ci] += factor * np.array([m[k] for k in STAT_METRICS])
                    for start in range(0, n_boot, 64):
                        weights = counts[start:start + 64, inverse]
                        draws[ai, ci, start:start + 64] += factor * weighted_statistics(data['y'], p, weights)
        print(f'Bootstrapped fold {fold}', flush=True)
    def intervals(values, samples, alpha=.05):
        bounds = np.quantile(samples, [alpha / 2, 1 - alpha / 2], axis=0)
        return {k: {'estimate': float(values[j]), 'low': float(bounds[0, j]),
                    'high': float(bounds[1, j]), 'confidence': 1 - alpha}
                for j, k in enumerate(STAT_METRICS)}
    by_arm, deltas, degradation = {}, {}, {}
    for ai, arm in enumerate(ARMS):
        by_arm[arm] = {c: intervals(point[ai, ci], draws[ai, ci]) for ci, c in enumerate(selected_conditions)}
        degradation[arm] = {}
        if 'reference' in selected_conditions:
            ri = selected_conditions.index('reference')
            for ci, c in enumerate(selected_conditions):
                if c != 'reference':
                    degradation[arm][c] = intervals(point[ai, ci] - point[ai, ri],
                                                   draws[ai, ci] - draws[ai, ri])
    for ci, condition in enumerate(selected_conditions):
        deltas[condition] = intervals(point[1, ci] - point[0, ci], draws[1, ci] - draws[0, ci])
    primary = None
    if 'low' in selected_conditions:
        ci = selected_conditions.index('low')
        primary = intervals(point[1, ci] - point[0, ci], draws[1, ci] - draws[0, ci], .025)['auc']
    descriptive = {}
    for arm in ARMS:
        descriptive[arm] = {}
        for condition in selected_conditions:
            values = defaultdict(list)
            for row in detailed:
                if row['arm'] == arm and row['condition'] == condition:
                    values[(row['fold'], row['seed'])].append([row[k] for k in METRICS])
            means = np.array([np.mean(rows, axis=0) for rows in values.values()])
            descriptive[arm][condition] = {
                k: {'mean': float(means[:, j].mean()),
                    'sd_across_fold_seed_runs': float(means[:, j].std(ddof=1)) if len(means) > 1 else None}
                for j, k in enumerate(METRICS)}
    return {'primary_low_auc_mixed_minus_reference': primary, 'metrics': by_arm,
            'mixed_minus_reference_training': deltas, 'degraded_minus_reference_image': degradation,
            'fold_seed_realization_metrics': detailed,
            'descriptive_fold_seed_summary': descriptive,
            'test_units_by_fold': {fold: {'sources': len(data['y']),
                                         'groups': len(set(data['groups'])),
                                         'normal_sources': int((data['y'] == 0).sum()),
                                         'OSCC_sources': int((data['y'] == 1).sum())}
                                   for fold, data in folds.items()},
            'analysis': {'bootstrap_replicates': n_boot, 'bootstrap_seed': seed,
                         'aggregation': 'mean realization metric, then mean seed metric, then equal fold mean',
                         'unit': 'whole source groups within outer fold and class-presence stratum',
                         'primary_interval': '97.5%: Bonferroni adjustment for two dataset contrasts',
                         'limitation': 'Conditional on fitted predictions; overlapping CV training sets and retraining uncertainty are not captured. Small group counts limit interval reliability.',
                         'descriptive_sd': 'SD across fold/seed means is descriptive; these fitted runs are correlated.',
                         'no_p_values': 'No independent-fold t-test or claim of clinical equivalence.'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['alexandria', 'orchid', 'rahman'], required=True)
    parser.add_argument('--runs', type=Path, default=Path('cv_runs_v1'))
    parser.add_argument('--manifests', type=Path, default=Path('cv_manifests_v1'))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--bootstraps', type=int, default=5000)
    args = parser.parse_args()
    if len(args.conditions) != len(set(args.conditions)):
        parser.error('Conditions must be unique.')
    folds = load_experiment(args.runs, args.manifests, args.dataset)
    result = summarize(folds, args.conditions, args.bootstraps)
    result['dataset'] = args.dataset
    result['protocol'] = VERSION
    out = args.runs / args.dataset / 'summary'
    atomic_json(out / 'statistics.json', result)
    lines = [f'# {args.dataset}: grouped CV results', '',
             'Intervals condition on fitted predictions, not the full retraining process.', '',
             '| Arm | Condition | AUC (95% interval) | Sensitivity | Specificity | Brier |',
             '|---|---|---|---:|---:|---:|']
    for arm, values in result['metrics'].items():
        for condition, metrics in values.items():
            auc = metrics['auc']
            lines.append(f'| {arm} | {condition} | {auc["estimate"]:.4f} ({auc["low"]:.4f}, {auc["high"]:.4f}) | '
                         f'{metrics["sensitivity"]["estimate"]:.4f} | {metrics["specificity"]["estimate"]:.4f} | '
                         f'{metrics["brier"]["estimate"]:.4f} |')
    primary = result['primary_low_auc_mixed_minus_reference']
    if primary:
        lines += ['', f'Primary low-quality AUC difference: {primary["estimate"]:.4f}; '
                  f'conditional 97.5% interval [{primary["low"]:.4f}, {primary["high"]:.4f}].']
    with atomic_output(out / 'report.md', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
