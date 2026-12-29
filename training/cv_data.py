"""Group-verified CV manifests; no directory relabeling or implicit patient inference."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data_integrity import (atomic_json, atomic_output, curate_inventory, digest,
                            file_hash, image_paths, linked_groups, scan_inventory)
from cv_protocol import VERSION

ORCHID = re.compile(r'^(normal|osmf|wdoscc|mdoscc|pdoscc)_\d+_(o-\d+-\d+-\d+)-\d+\.png$', re.I)
_CHECKED = {}


def eligible_inventory(inventory, dataset):
    eligible, omitted = {}, {}
    for path, item in inventory.items():
        if item['label'] not in ('Normal', 'OSCC'):
            raise ValueError(f'Unexpected source class: {path}')
        if dataset == 'orchid':
            match = ORCHID.fullmatch(Path(path).name)
            if not match:
                raise ValueError(f'Unrecognized ORCHID source name: {path}')
            category = match[1].lower()
            expected = 'Normal' if category in ('normal', 'osmf') else 'OSCC'
            if item['label'] != expected:
                raise ValueError(f'ORCHID category/folder disagreement: {path}')
            if category == 'osmf':
                omitted[path] = {'reason': 'OSMF_outside_normal_vs_OSCC_task'}
                continue
        eligible[path] = item
    return eligible, omitted


def read_group_map(path, eligible):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    mapping = {}
    for row in rows:
        rel, group = row.get('file', ''), row.get('group_id', '').strip()
        if rel in mapping or not group:
            raise ValueError('Group map contains a repeated file or blank reviewed group_id.')
        mapping[rel] = group
    if set(mapping) != set(eligible):
        raise ValueError('Group map must cover every eligible source exactly once (excluding OSMF).')
    return mapping


def make_folds(inventory, dataset, raw_groups, evidence, seed=2026):
    eligible, omitted = eligible_inventory(inventory, dataset)
    if set(raw_groups) != set(eligible) or any(not str(g).strip() for g in raw_groups.values()):
        raise ValueError('Missing or invalid source groups.')
    accepted, exclusions = curate_inventory(eligible)
    groups = linked_groups(eligible, accepted, lambda p, _: raw_groups[p], 5)
    y = np.array([int(eligible[p]['label'] == 'OSCC') for p in accepted])
    g = np.array([groups[p] for p in accepted])
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = []
    for fold, (development, test) in enumerate(splitter.split(accepted, y, g), 1):
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold)
        candidates = list(inner.split(development, y[development], g[development]))
        feasible = [(i, tr, va) for i, (tr, va) in enumerate(candidates)
                    if all(len(set(g[development[idx]][y[development[idx]] == label])) >= 2
                           for idx in (tr, va) for label in (0, 1))]
        if not feasible:
            raise ValueError('No inner group split has at least two groups per class in train/validation.')
        inner_index, tr, va = feasible[0]
        splits = {name: sorted(accepted[i] for i in indices) for name, indices in
                  [('train', development[tr]), ('val', development[va]), ('test', test)]}
        payload = {'meta': {'curation_version': 2, 'cv_version': VERSION, 'dataset': dataset,
                            'fold': fold, 'split_seed': seed, 'classes': ['Normal', 'OSCC'],
                            'group_split': 'block', 'block_size': 5,
                            'grouping_evidence': evidence, 'inner_folds': 5,
                            'inner_fold': inner_index + 1},
                   'inventory': inventory, 'raw_groups': raw_groups, 'group_ids': groups,
                   'exclusions': {**omitted, **exclusions}, **splits}
        validate(payload)
        folds.append(payload)
    test_paths = [p for payload in folds for p in payload['test']]
    if len(test_paths) != len(set(test_paths)) or set(test_paths) != set(accepted):
        raise ValueError('Outer folds must test every retained source exactly once.')
    return folds


def validate(payload):
    meta = payload['meta']
    if meta.get('cv_version') != VERSION or meta.get('dataset') not in ('alexandria', 'rahman', 'orchid'):
        raise ValueError('Unknown CV manifest protocol.')
    if meta.get('fold') not in (1, 2, 3) or meta.get('classes') != ['Normal', 'OSCC']:
        raise ValueError('Invalid fold or class order.')
    eligible, omitted = eligible_inventory(payload['inventory'], meta['dataset'])
    raw = payload['raw_groups']
    if set(raw) != set(eligible) or any(not isinstance(g, str) or not g.strip() for g in raw.values()):
        raise ValueError('Invalid source group map.')
    if meta['dataset'] == 'alexandria':
        from alexandria import check_design
        check_design(payload)
    elif meta['dataset'] == 'rahman':
        from data_loader import group_key
        if raw != {p: group_key(p, 5) for p in eligible}:
            raise ValueError('Rahman acquisition grouping changed.')
    elif not all(meta.get('grouping_evidence', {}).get(k)
                 for k in ('map_sha256', 'review_note', 'review_note_sha256')):
        raise ValueError('ORCHID requires an explicit reviewed mapping and evidence note.')
    if meta['dataset'] == 'alexandria':
        from alexandria import source_map
        _, _, groups, exclusions, _ = source_map()
        accepted = sorted(groups)
    else:
        accepted, exclusions = curate_inventory(eligible)
        groups = linked_groups(eligible, accepted, lambda p, _: raw[p], 5)
    if payload['group_ids'] != groups or payload['exclusions'] != {**omitted, **exclusions}:
        raise ValueError('Curation or content-linked grouping mismatch.')
    seen, owners = set(), {}
    for split in ('train', 'val', 'test'):
        paths = payload[split]
        if len(paths) != len(set(paths)) or seen.intersection(paths) or not set(paths) <= set(groups):
            raise ValueError('Repeated, excluded, or unknown split members.')
        seen.update(paths)
        for label in ('Normal', 'OSCC'):
            units = {groups[p] for p in paths if eligible[p]['label'] == label}
            if len(units) < 2:
                raise ValueError(f'{split} needs at least two groups per class; review fold feasibility.')
        for p in paths:
            if groups[p] in owners and owners[groups[p]] != split:
                raise ValueError('A patient/source/content group crosses partitions.')
            owners[groups[p]] = split
    if seen != set(accepted):
        raise ValueError('Not every retained source is assigned exactly once.')
    return groups


def verify(path, root, payload):
    groups = validate(payload)
    if payload['meta']['dataset'] == 'alexandria':
        from alexandria import paths_at
        paths = paths_at(root)
    else:
        paths = image_paths(root)
    if set(paths) != set(payload['inventory']):
        raise ValueError('Source inventory changed since CV preparation.')
    root = Path(root)
    signature = tuple((p, (root / p).stat().st_size, (root / p).stat().st_mtime_ns) for p in paths)
    key = (str(root.resolve()), digest(payload))
    if _CHECKED.get(key) != signature:
        for p in paths:
            if file_hash(root / p) != payload['inventory'][p]['sha256']:
                raise ValueError(f'Source changed since CV preparation: {p}')
        _CHECKED[key] = signature
    return payload, groups, {'manifest_sha256': digest(payload),
                             'dataset_sha256': digest(payload['inventory']),
                             'class_names': ['Normal', 'OSCC'],
                             'cv_version': VERSION, 'dataset': payload['meta']['dataset'],
                             'fold': payload['meta']['fold']}


def sampling_weights(paths, labels, groups):
    """Equal class -> group-within-class -> image -> quality-pool mass."""
    group_counts = Counter((label, groups[p]) for p, label in zip(paths, labels))
    per_class = defaultdict(set)
    for label, group in group_counts:
        per_class[label].add(group)
    if set(per_class) != {0, 1}:
        raise ValueError('Both diagnoses are required for balanced sampling.')
    return [1.0 / (len(per_class[label]) * group_counts[(label, groups[p])])
            for p, label in zip(paths, labels)]


def main():
    import argparse
    from cv_protocol import DATASETS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--out', type=Path, default=Path('cv_manifests_v1'))
    parser.add_argument('--group-map', type=Path)
    parser.add_argument('--grouping-evidence', type=Path,
                        help='Review note documenting source identities and cross-class ID reconciliation.')
    parser.add_argument('--candidate-template', type=Path,
                        help='Write an UNREVIEWED ORCHID map template and exit, without preparing folds.')
    args = parser.parse_args()
    if args.dataset == 'alexandria':
        parser.error('Use python alexandria.py prepare for the nested v1 release and audited case links.')
    root = args.root or Path(DATASETS[args.dataset])
    if args.candidate_template:
        if args.dataset != 'orchid' or args.candidate_template.exists():
            parser.error('Candidate templates require ORCHID and a new output path.')
        inventory = {p: {'label': p.split('/')[0]} for p in image_paths(root)}
        eligible, _ = eligible_inventory(inventory, 'orchid')
        with atomic_output(args.candidate_template, newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['file', 'candidate_stem_NOT_verified_patient', 'group_id'])
            for p in eligible:
                writer.writerow([p, ORCHID.fullmatch(Path(p).name)[2], ''])
        print('Template only: reconcile identities with source records and fill group_id before preparation.')
        return
    if args.dataset == 'orchid' and not (args.group_map and args.grouping_evidence):
        parser.error('ORCHID requires --group-map and --grouping-evidence; candidate filenames are not verified patients.')
    out = args.out / args.dataset
    if out.exists():
        parser.error('Output already exists; use a new versioned manifest directory.')
    print(f'Hashing source images in {root}; no source files will be changed.', flush=True)
    inventory = scan_inventory(root)
    eligible, _ = eligible_inventory(inventory, args.dataset)
    if args.dataset == 'orchid':
        raw = read_group_map(args.group_map, eligible)
        note = args.grouping_evidence.read_text(encoding='utf-8').strip()
        if not note:
            parser.error('Grouping evidence note must not be empty.')
        evidence = {'map_sha256': file_hash(args.group_map), 'review_note': note,
                    'review_note_sha256': file_hash(args.grouping_evidence),
                    'status': 'user_supplied_reviewed_mapping_not_independently_authenticated'}
    else:
        from data_loader import group_key
        raw = {p: group_key(p, 5) for p in eligible}
        evidence = {'status': 'acquisition_block_proxy_not_verified_patients'}
    folds = make_folds(inventory, args.dataset, raw, evidence)
    for fold in folds:
        atomic_json(out / f'fold{fold["meta"]["fold"]}.json', fold)
    atomic_json(out / 'summary.json', {
        'protocol': VERSION, 'dataset': args.dataset, 'source_images': len(inventory),
        'retained_images': len(folds[0]['group_ids']), 'exclusions': folds[0]['exclusions'],
        'folds': [{name: dict(Counter(inventory[p]['label'] for p in f[name]))
                   for name in ('train', 'val', 'test')} for f in folds]})
    print(f'Prepared three fixed outer folds in {out}')


if __name__ == '__main__':
    main()
