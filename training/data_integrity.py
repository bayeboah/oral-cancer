"""Content-aware manifests. Source images are never moved, deleted, or relabelled."""
import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from spatial_protocol import is_spatial, quality_profile, SOURCE_CANVAS
from detail_protocol import is_detail, detail_spec

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
_VERIFIED = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def image_paths(root):
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.glob('*/*')
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def scan_inventory(root):
    inventory = {}
    for rel in image_paths(root):
        path = Path(root) / rel
        with Image.open(path) as source:
            rgb = source.convert('RGB')
            h = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        inventory[rel] = {'label': rel.split('/')[0], 'sha256': file_hash(path),
                          'pixel_sha256': h}
    if not inventory:
        raise RuntimeError(f'No images found in {root}')
    return inventory


def curate_inventory(inventory):
    buckets = defaultdict(list)
    for rel, item in inventory.items():
        buckets[item['pixel_sha256']].append(rel)
    accepted, exclusions = [], {}
    for paths in buckets.values():
        paths.sort()
        if len({inventory[p]['label'] for p in paths}) > 1:
            for p in paths:
                exclusions[p] = {'reason': 'unresolved_label_conflict', 'copies': paths}
        else:
            accepted.append(paths[0])
            for p in paths[1:]:
                exclusions[p] = {'reason': 'same_label_duplicate', 'retained': paths[0]}
    return sorted(accepted), exclusions


def linked_groups(inventory, accepted, group_key, block_size):
    """Link blocks connected by same-label duplicate content before deduplication."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    buckets = defaultdict(list)
    for rel, item in inventory.items():
        buckets[item['pixel_sha256']].append(rel)
    for paths in buckets.values():
        if len({inventory[p]['label'] for p in paths}) == 1:
            roots = sorted({find(group_key(p, block_size)) for p in paths})
            for root in roots[1:]:
                parent[find(root)] = find(roots[0])
    return {p: find(group_key(p, block_size)) for p in accepted}


def validate_membership(payload, group_key):
    inventory = payload['inventory']
    accepted, exclusions = curate_inventory(inventory)
    if payload.get('exclusions') != exclusions:
        raise RuntimeError('Manifest exclusions differ from the content-based curation policy.')
    meta = payload['meta']
    block_size = meta['block_size'] if meta['group_split'] == 'block' else 1
    groups = linked_groups(inventory, accepted, group_key, block_size)
    if payload.get('group_ids') != groups:
        raise RuntimeError('Manifest group identities differ from content-linked acquisition blocks.')
    seen_paths, seen_groups = {}, {}
    for split in ('train', 'val', 'test'):
        paths = payload[split]
        if not paths:
            raise RuntimeError(f'Empty {split} split.')
        for p in paths:
            if p not in groups:
                raise RuntimeError(f'Excluded or unknown image in {split}: {p}')
            if p in seen_paths:
                raise RuntimeError(f'Repeated image in splits: {p}')
            seen_paths[p] = split
            g = groups[p]
            if g in seen_groups and seen_groups[g] != split:
                raise RuntimeError(f'Acquisition/content group crosses splits: {g}')
            seen_groups[g] = split
        if set(inventory[p]['label'] for p in paths) != set(meta['classes']):
            raise RuntimeError(f'{split} must contain every class.')
    if set(seen_paths) != set(accepted):
        raise RuntimeError('Manifest must assign every retained source exactly once.')
    return groups


def verify_manifest(path, root, group_key):
    """Require a curated manifest; verify actual file content once per process/state."""
    path, root = Path(path), Path(root)
    if not path.is_file():
        raise FileNotFoundError(f'Missing split manifest: {path}. Run prepare_curated_splits.py first.')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('meta', {}).get('curation_version') == 2:
        from cv_data import verify
        return verify(path, root, payload)
    if payload.get('meta', {}).get('curation_version') != 1:
        raise RuntimeError('Unverified legacy split. Create a new manifest with prepare_curated_splits.py.')
    groups = validate_membership(payload, group_key)
    paths = image_paths(root)
    if set(paths) != set(payload['inventory']):
        raise RuntimeError('Dataset file inventory changed. Create a new versioned manifest.')
    signature = tuple((p, (root / p).stat().st_size, (root / p).stat().st_mtime_ns) for p in paths)
    manifest_digest = digest(payload)
    key = (str(path.resolve()), str(root.resolve()), manifest_digest)
    if _VERIFIED.get(key) != signature:
        for p in paths:
            if file_hash(root / p) != payload['inventory'][p]['sha256']:
                raise RuntimeError(f'Image content changed since curation: {p}')
        _VERIFIED[key] = signature
    provenance = {'manifest_sha256': manifest_digest,
                  'dataset_sha256': digest(payload['inventory']),
                  'class_names': payload['meta']['classes']}
    return payload, groups, provenance


PREPROCESSING_FIELDS = ('image_size', 'interpolation', 'crop_strategy', 'quality_mode',
                        'quality_eval_seed', 'in_channels', 'num_classes', 'eval_aug')


def checkpoint_provenance(config):
    result = {'data': config.data_provenance,
            'preprocessing': {k: getattr(config, k) for k in PREPROCESSING_FIELDS},
            'quality_profile': quality_profile(config)}
    from cv_protocol import active as cv_active, spec as cv_spec
    if cv_active(config):
        result['shared_cv'] = cv_spec(config)
    if is_detail(config):
        result['detail_preprocessing'] = detail_spec(config)
    if is_spatial(config):
        result['spatial_preprocessing'] = {
            'protocol': config.spatial_protocol, 'source_long_side': SOURCE_CANVAS,
            'corruption_stage': 'before_arm_resize',
            'padding': 'center_constant_white' if config.crop_strategy == 'letterbox' else 'none',
        }
    if getattr(config, 'experiment_id', ''):
        result['training_experiment'] = {
            'id': config.experiment_id, 'appearance_profile': config.appearance_profile,
            'train_sampler': config.train_sampler, 'label_smoothing': config.label_smoothing,
            'protocol': 'detail_v1' if is_detail(config) else 'spatial_v1' if is_spatial(config) else 'ablation_v1',
        }
    return result


def verify_checkpoint_provenance(checkpoint, config):
    expected = checkpoint_provenance(config)
    if checkpoint.get('provenance') != expected:
        raise RuntimeError('Checkpoint data/split/preprocessing provenance does not match this evaluation. '
                           'Use the original verified manifest and settings, or retrain on the curated data.')
    if checkpoint.get('class_names') != config.data_provenance['class_names']:
        raise RuntimeError('Checkpoint class order does not match the verified dataset.')


@contextmanager
def atomic_output(path, mode='w', **kwargs):
    """Replace a completed output only after its new contents reach disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open(mode, **kwargs) as fh:
        yield fh
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp, path)


def atomic_json(path, value):
    with atomic_output(path, encoding='utf-8') as fh:
        json.dump(value, fh, indent=2, default=float)
