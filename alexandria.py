"""Frozen Alexandria v1 source catalogue and overlap-constrained CV design."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from cv_protocol import DATASETS, VERSION
from data_integrity import EXTENSIONS, atomic_json, digest, file_hash

PREP = Path(__file__).resolve().parent / 'cv_preparation'
CATALOG = PREP / 'alexandria_inventory.csv'
LINKS = PREP / 'alexandria_links.csv'
SEED = 2026
PARTS = ('train', 'val', 'test')


def paths_at(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob('*')
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def records(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def source_map():
    inventory, raw, omitted = {}, {}, {}
    parent = {}

    def find(g):
        parent.setdefault(g, g)
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    def join(a, b):
        left, right = sorted((find(a), find(b)))
        parent[right] = left

    # A shared number may be coincidental. Co-locate it within class as
    # an extra precaution, without assigning a patient identity.
    numbered = {}
    for row in records(CATALOG):
        p, label, key = row['file'], row['label'], row['local_case_key']
        token = (label, row['case_token'])
        if p in inventory or key != f"{label}/{row['magnification']}x/case-{token[1]}":
            raise ValueError(f'Invalid catalogue record {p}')
        inventory[p] = dict(label=label, sha256=row['source_sha256'],
                            pixel_sha256=row['pixel_sha256'], magnification=int(row['magnification']))
        raw[p] = key
        join(key, numbered.setdefault(token, key))

    edges = set()
    for row in records(LINKS):
        a, b = row['file_a'], row['file_b']
        if (raw[a], raw[b]) != (row['group_a'], row['group_b']):
            raise ValueError('Reviewed case link differs from catalogue')
        join(raw[a], raw[b])
        edges.add(tuple(sorted((raw[a], raw[b]))))
        if row['visual_finding'] == 'near_identical_field_annotation_differences':
            if inventory[a]['label'] != inventory[b]['label']:
                raise ValueError('Unresolved label conflict')
            keep, drop = sorted((a, b))
            omitted[drop] = dict(reason='same_field_scale_annotation_difference', retained=keep)

    if (len(inventory), len(set(raw.values())), len(edges), len(omitted)) != (1778, 164, 23, 4):
        raise ValueError('Unexpected Alexandria v1 evidence')
    # Union before exclusion so a removed copy cannot break a link.
    groups = {p: find(g) for p, g in raw.items() if p not in omitted}
    evidence = dict(status='case_and_overlap_proxy_patient_independence_unverified',
                    doi='10.17632/7m9zkcx539.1', catalogue_sha256=file_hash(CATALOG),
                    reviewed_links_sha256=file_hash(LINKS), reviewed_case_links=len(edges),
                    co_locate_equal_numbers_within_class=True,
                    duplicate_rule='retain first relative path in lexical order')
    return inventory, raw, groups, omitted, evidence


def partition(paths, inventory, groups, n, seed):
    """Greedily balance four image strata and per-class group support."""
    members = defaultdict(list)
    for p in sorted(paths):
        members[groups[p]].append(p)
    vectors = {}
    for g, files in members.items():
        vec = np.zeros(6)
        for p in files:
            row = inventory[p]
            label = int(row['label'] == 'OSCC')
            vec[2 * label + int(row['magnification'] == 400)] += 1
            vec[4 + label] = 1
        vectors[g] = vec
    target = sum(vectors.values()) / n
    if min(target) <= 0:
        raise ValueError('Missing diagnosis or magnification')
    weights = np.array([1., 1., 1., 1., .4, .4])
    rng = random.Random(seed)
    order = sorted(members)
    rng.shuffle(order)
    order.sort(key=lambda g: -max(vectors[g][:4] / target[:4]))
    totals = np.zeros((n, 6))
    parts = [[] for _ in range(n)]
    for g in order:
        v = vectors[g]
        # Increment in total weighted squared deviation for each assignment.
        cost = (((totals + v - target) / target)**2 -
                ((totals - target) / target)**2) @ weights
        i = int(cost.argmin())
        totals[i] += v
        parts[i].extend(members[g])
    return [sorted(part) for part in parts], ((totals / target - 1)**2) @ weights


def build():
    inv, raw, groups, exclusions, evidence = source_map()
    outer, _ = partition(groups, inv, groups, 3, SEED)
    folds = []
    for fold, test in enumerate(outer, 1):
        dev = set(groups).difference(test)
        inner, costs = partition(dev, inv, groups, 5, SEED + fold)
        index = int(costs.argmin())
        val = inner[index]
        meta = dict(curation_version=2, cv_version=VERSION, dataset='alexandria',
                    classes=['Normal', 'OSCC'], fold=fold, split_seed=SEED,
                    group_split='case_overlap', block_size=1, grouping_evidence=evidence,
                    allocation='balanced_class_magnification_groups_v1',
                    inner_folds=5, inner_fold=index + 1)
        folds.append(dict(meta=meta, inventory=inv, raw_groups=raw, group_ids=groups,
                          exclusions=exclusions, train=sorted(dev.difference(val)), val=val, test=test))
    return folds


@lru_cache(maxsize=1)
def frozen_hashes():
    return tuple(digest(f) for f in build())


def check_design(payload):
    if digest(payload) != frozen_hashes()[payload['meta']['fold'] - 1]:
        raise ValueError('Alexandria fold differs from the audited source, links or allocation')


def summary(folds):
    first = folds[0]
    groups, inv = first['group_ids'], first['inventory']
    def counts(paths):
        return dict(images=len(paths), groups=len({groups[p] for p in paths}),
                    strata=dict(sorted(Counter(f"{inv[p]['label']}_{inv[p]['magnification']}x"
                                               for p in paths).items())))
    return dict(source_images=len(inv), retained=counts(groups), exclusions=first['exclusions'],
                grouping=first['meta']['grouping_evidence'],
                folds=[{k: counts(f[k]) for k in PARTS} for f in folds])


def main():
    from cv_data import validate, verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check'])
    parser.add_argument('--root', type=Path, default=Path(DATASETS['alexandria']))
    parser.add_argument('--manifests', type=Path, default=Path('cv_manifests_v1'))
    args = parser.parse_args()
    out = args.manifests / 'alexandria'
    if args.action == 'prepare':
        if out.exists():
            parser.error('Destination exists. Use check or a new --manifests directory.')
        folds = build()
    else:
        folds = [json.loads((out / f'fold{i}.json').read_text(encoding='utf-8')) for i in (1, 2, 3)]
    seen, held = set(), set()
    for i, f in enumerate(folds, 1):
        if f['meta']['dataset'] != 'alexandria' or f['meta']['fold'] != i:
            raise ValueError('Incorrect fold identity')
        validate(f)
        units = {f['group_ids'][p] for p in f['test']}
        if held & units or seen.intersection(f['test']):
            raise ValueError('Repeated held-out groups or files')
        held.update(units)
        seen.update(f['test'])
    if seen != set(folds[0]['group_ids']):
        raise ValueError('Incomplete outer coverage')
    # The frozen design check above binds all three folds to the same files.
    verify(out / 'fold1.json', args.root, folds[0])
    result = summary(folds)
    if args.action == 'prepare':
        for i, f in enumerate(folds, 1):
            atomic_json(out / f'fold{i}.json', f)
        atomic_json(out / 'summary.json', result)
    elif result != json.loads((out / 'summary.json').read_text(encoding='utf-8')):
        raise ValueError('Summary differs from frozen folds')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
