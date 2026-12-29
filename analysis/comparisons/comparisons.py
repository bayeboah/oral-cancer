"""Verify all 4,536 quality-v2 prediction CSVs (9 arms x 2 datasets x 252 CSVs)
and compute exact 5,000-draw paired group-bootstrap contrasts (seed=2026)
for Proposed minus every comparator on Alexandria and ORCHID.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parent.parent
sys.path.insert(0, str(ROOT / 'training'))

import numpy as np
from cv_protocol import CONDITIONS, FOLDS, REALIZATIONS, SEEDS
from data_integrity import atomic_json
from metrics import binary_metrics

STAT_METRICS = ('auc', 'auprc', 'balanced_accuracy', 'sensitivity', 'specificity', 'brier')


def weighted_statistics(y, p, weights):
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
    unique, inverse = np.unique(groups, return_inverse=True)
    strata = defaultdict(list)
    for index in range(len(unique)):
        strata[tuple(sorted(set(np.asarray(y)[inverse == index])))].append(index)
    counts = np.zeros((n_boot, len(unique)), dtype=np.int32)
    for members in strata.values():
        counts[:, members] = rng.multinomial(len(members), np.ones(len(members)) / len(members), n_boot)
    return counts, inverse


def conditions():
    return [(name, r) for name in CONDITIONS
            for r in (range(1) if name == 'reference' else range(REALIZATIONS))]


def read_predictions(path, expected_paths=None, expected_labels=None, expected_groups=None):
    with open(path, newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    paths = [r['file'] for r in rows]
    labels = np.array([int(r['y_true']) for r in rows])
    probabilities = np.array([float(r['y_prob']) for r in rows])
    groups = [r['group'] for r in rows]
    assert rows and len(paths) == len(set(paths)) and set(labels) <= {0, 1}
    assert np.all(np.isfinite(probabilities)) and not np.any((probabilities < 0) | (probabilities > 1))
    if expected_paths is not None:
        assert paths == list(expected_paths)
    if expected_labels is not None:
        assert np.array_equal(labels, expected_labels)
    if expected_groups is not None:
        assert groups == list(expected_groups)
    return rows, labels, probabilities

OUT_JSON = BUILD / 'q2_comparisons.json'
V2_ROOT = ROOT / 'results/quality'

COMPARATORS = (
    'reference_only',
    'shufflenetv2_x0_5',
    'mobilenetv3_small',
    'efficientnet_b0',
    'resnet18',
    'ablation_no_consistency',
    'ablation_no_context',
    'ablation_no_wavelet',
)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arm_draws(run_base, dataset, n_boot=5000, seed=2026):
    point = np.zeros((len(CONDITIONS), len(STAT_METRICS)))
    draws = np.zeros((len(CONDITIONS), n_boot, len(STAT_METRICS)))
    rng = np.random.default_rng(seed)
    verified = 0
    expected_keys = {f'{c}_r{r}' for c, r in conditions()}

    for fold in FOLDS:
        manifest = json.loads((ROOT / 'training/cv_manifests_v1' / dataset / f'fold{fold}.json').read_text(encoding='utf-8'))
        paths = manifest['test']
        groups = [manifest['group_ids'][p] for p in paths]
        y = np.array([int(manifest['inventory'][p]['label'] == 'OSCC') for p in paths])
        counts, inverse = group_draws(y, groups, n_boot, rng)

        probs = {}
        for s in SEEDS:
            assess = run_base / f'f{fold}' / f's{s}' / 'assessment'
            rec = json.loads((assess / 'evaluation.json').read_text(encoding='utf-8'))
            assert rec.get('complete') and set(rec['entries']) == expected_keys, f'Incomplete: {assess}'
            for cond, real in conditions():
                key = f'{cond}_r{real}'
                entry = rec['entries'][key]
                pfile = assess / entry['file']
                assert sha256_file(pfile) == entry['sha256'], f'SHA mismatch: {pfile}'
                verified += 1
                _, _, p = read_predictions(pfile, paths, y, groups)
                probs[(s, cond, real)] = p

        for ci, cond in enumerate(CONDITIONS):
            keys = [(s, c, r) for s in SEEDS for c, r in conditions() if c == cond]
            factor = 1.0 / (len(FOLDS) * len(keys))
            for k in keys:
                p = probs[k]
                m = binary_metrics(y, p)
                point[ci] += factor * np.array([m[mk] for mk in STAT_METRICS])
                for start in range(0, n_boot, 100):
                    w = counts[start:start + 100, inverse]
                    draws[ci, start:start + 100] += factor * weighted_statistics(y, p, w)

    assert verified == 252, f'Expected 252 verified files, got {verified}'
    return point, draws, verified


def fmt_ci(val, samples):
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        mk: {'estimate': float(val[mi]), 'low': float(lo[mi]), 'high': float(hi[mi])}
        for mi, mk in enumerate(STAT_METRICS)
    }


def main():
    total_verified = 0
    summary = {'verified_prediction_files_total': 0, 'datasets': {}}

    for dataset in ('alexandria', 'orchid'):
        print(f'=== Bootstrapping {dataset.upper()} (quality-v2) ===', flush=True)
        prop_base = V2_ROOT / 'context' / dataset
        prop_pt, prop_draws, v = load_arm_draws(prop_base, dataset)
        total_verified += v

        saved_stats = json.loads((prop_base / 'summary' / 'statistics.json').read_text(encoding='utf-8'))
        for ci, cond in enumerate(CONDITIONS):
            assert abs(prop_pt[ci, 0] - saved_stats['metrics'][cond]['auc']['estimate']) < 1e-8

        ds_out = {
            'proposed_minus_comparator': {},
            'no_consistency_minus_reference_only': {},
            'comparators_verified': {},
        }
        cache = {}

        for arm in COMPARATORS:
            print(f'  verifying & comparing {arm} on {dataset}...', flush=True)
            arm_base = V2_ROOT / 'extension' / arm / dataset
            arm_pt, arm_draws, v_arm = load_arm_draws(arm_base, dataset)
            total_verified += v_arm

            arm_saved = json.loads((arm_base / 'summary' / 'statistics.json').read_text(encoding='utf-8'))
            for ci, cond in enumerate(CONDITIONS):
                assert abs(arm_pt[ci, 0] - arm_saved['metrics'][cond]['auc']['estimate']) < 1e-8

            if arm in ('reference_only', 'ablation_no_consistency'):
                cache[arm] = (arm_pt, arm_draws)

            diff_pt = prop_pt - arm_pt
            diff_draws = prop_draws - arm_draws
            ds_out['proposed_minus_comparator'][arm] = {
                cond: fmt_ci(diff_pt[ci], diff_draws[ci])
                for ci, cond in enumerate(CONDITIONS)
            }
            ds_out['comparators_verified'][arm] = {
                'verified_files': v_arm,
                'statistics_sha256': sha256_file(arm_base / 'summary' / 'statistics.json'),
            }

        nc_pt, nc_draws = cache['ablation_no_consistency']
        ro_pt, ro_draws = cache['reference_only']
        ds_out['no_consistency_minus_reference_only'] = {
            cond: fmt_ci((nc_pt - ro_pt)[ci], (nc_draws - ro_draws)[ci])
            for ci, cond in enumerate(CONDITIONS)
        }
        summary['datasets'][dataset] = ds_out

    assert total_verified == 4536, f'Expected 4536 verified files, got {total_verified}'
    summary['verified_prediction_files_total'] = total_verified
    atomic_json(OUT_JSON, summary)
    print(f'\nALL {total_verified} PREDICTION FILES CRYPTOGRAPHICALLY VERIFIED!', flush=True)

    for dataset in ('alexandria', 'orchid'):
        print(f'\n--- {dataset.upper()}: Proposed MINUS Comparator (Main Low, Colour, Low-Light) ---')
        for arm, conds in summary['datasets'][dataset]['proposed_minus_comparator'].items():
            for c in ('low', 'colour', 'low_light'):
                da = conds[c]['auc']
                db = conds[c]['balanced_accuracy']
                print(f'  vs {arm:24s} [{c:9s}]: dAUC={da["estimate"]:+.4f} ({da["low"]:+.4f}, {da["high"]:+.4f}) | '
                      f'dBalAcc={db["estimate"]*100:+.2f} pp ({db["low"]*100:+.2f}, {db["high"]*100:+.2f})')


if __name__ == '__main__':
    main()

