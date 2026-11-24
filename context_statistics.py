"""Conditional group-bootstrap reporting for one quality-consistency recipe."""
import copy
import json
from collections import defaultdict

import numpy as np

from cv_evaluate import METRICS, conditions, read_predictions
from cv_protocol import CONDITIONS, FOLDS, SEEDS
from cv_report import STAT_METRICS, group_draws, weighted_statistics
from data_integrity import atomic_json, atomic_output, file_hash
from metrics import binary_metrics
from context_training import run_lock
from context_study import VERSION, directory, manifests_for, verify_run
from context_assessment import evaluation_identity


def load_experiment(args):
    payloads = manifests_for(args)
    folds, shared = {}, None
    expected = {f'{c}_r{r}' for c, r in conditions()}
    for fold, payload in payloads.items():
        paths = payload['test']
        groups = [payload['group_ids'][p] for p in paths]
        y = np.array([int(payload['inventory'][p]['label'] == 'OSCC') for p in paths])
        probabilities, audit = {}, []
        for seed in SEEDS:
            run = copy.copy(args)
            run.fold, run.seed = fold, seed
            completed, study = verify_run(run, payload=payload)
            identity = copy.deepcopy(completed['identity'])
            for key in ('fold', 'seed', 'workers'):
                identity['settings'].pop(key)
            identity.pop('data')
            # Allow CPU/GPU model names to differ across jobs, but require the
            # same numerical precision and software versions during training.
            for key in ('device', 'gpu'):
                identity['environment'].pop(key)
            if shared is not None and identity != shared:
                raise ValueError('Training recipe, implementation or software differs across runs.')
            shared = identity
            out = directory(run) / 'assessment'
            record = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
            if not record.get('complete') or set(record['entries']) != expected:
                raise ValueError(f'Incomplete evaluation: {out}')
            if record['identity'] != evaluation_identity(run, completed, study):
                raise ValueError('Evaluation provenance/condition schedule differs.')
            for condition, realization in conditions():
                key = f'{condition}_r{realization}'
                entry = record['entries'][key]
                name = f'predictions_{key}.csv'
                if (entry['file'] != name or entry['condition'] != condition
                        or entry['realization'] != realization or file_hash(out / name) != entry['sha256']):
                    raise ValueError('Prediction filename/condition/hash mismatch.')
                _, _, p = read_predictions(out / name, paths, y, groups)
                probabilities[(seed, condition, realization)] = p
            audit.append({'seed': seed, 'best_epoch': completed['best_epoch'],
                          'epochs_completed': completed['epochs_completed'],
                          'optimizer_steps': completed['optimizer_steps'],
                          'completion_sha256': file_hash(directory(run) / 'completed.json'),
                          'evaluation_sha256': file_hash(out / 'evaluation.json')})
        folds[fold] = {'y': y, 'groups': groups, 'paths': paths, 'p': probabilities,
                       'runs': audit, 'grouping_evidence': payload['meta']['grouping_evidence']}
    return folds


from quality_statistics import summarize


def report(args):
    from pathlib import Path
    out = Path(args.runs) / args.dataset / 'summary'
    with run_lock(out):
        folds = load_experiment(args)
        result = summarize(folds, args.bootstraps)
        result.update(dataset=args.dataset, protocol=VERSION,
                      grouping_evidence=folds[1]['grouping_evidence'],
                      run_audit={f: d['runs'] for f, d in folds.items()})
        atomic_json(out / 'statistics.json', result)
        lines = [f'# {args.dataset}: single-recipe quality robustness', '',
                 'One consistency-trained model per fitted run; nine runs assess variability, no ensemble.',
                 'AUC intervals are conditional, descriptive 95% group-bootstrap intervals.', '',
                 '| Condition | AUC (95% interval) | Sensitivity | Specificity | Balanced accuracy | Brier |',
                 '|---|---|---:|---:|---:|---:|']
        for name, m in result['metrics'].items():
            a = m['auc']
            lines.append(f'| {name} | {a["estimate"]:.4f} ({a["low"]:.4f}, {a["high"]:.4f}) | '
                         f'{m["sensitivity"]["estimate"]:.4f} | {m["specificity"]["estimate"]:.4f} | '
                         f'{m["balanced_accuracy"]["estimate"]:.4f} | {m["brier"]["estimate"]:.4f} |')
        lines += ['', '| Degraded minus reference | AUC difference (95% interval) |', '|---|---|']
        for name, m in result['degraded_minus_reference_image'].items():
            a = m['auc']
            lines.append(f'| {name} | {a["estimate"]:.4f} ({a["low"]:.4f}, {a["high"]:.4f}) |')
        lines += ['', 'Group evidence: ' + json.dumps(result['grouping_evidence']), '',
                  result['analysis']['limitation'], '', result['analysis']['no_causal_claim'],
                  'Synthetic stress conditions do not establish real-scanner or clinical deployment performance.',
                  'Full metrics, intervals, run variation and source/group counts are in statistics.json.']
        with atomic_output(out / 'report.md', encoding='utf-8') as stream:
            stream.write('\n'.join(lines) + '\n')
        print('\n'.join(lines), flush=True)
        return result
