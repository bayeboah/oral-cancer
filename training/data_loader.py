"""
Data pipeline.

Source files must match a content-audited manifest prepared explicitly with
prepare_curated_splits.py. Conflicting duplicate labels are excluded, identical
same-label images are deduplicated, and connected acquisition blocks stay together.
Filename blocks are a dependence proxy; patient independence is not established.

The main scripts use paired high/reference and simulated low-quality views.
Splitting precedes augmentation; validation/test corruptions are fixed per image.
"""
import json
import hashlib
import os
import re
from collections import Counter, defaultdict

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from data_integrity import verify_manifest
from spatial_protocol import is_spatial, SOURCE_CANVAS, quality_profile
from detail_protocol import is_detail, verify_rahman

IMG_EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')

# `<anything>_<number>` -- e.g. First_Set_OSCC_100x_137 -> ('First_Set_OSCC_100x', 137)
_SEQ_RE = re.compile(r'^(?P<prefix>.+?)_(?P<num>\d+)$')

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

_INTERP = {'linear': cv2.INTER_LINEAR, 'area': cv2.INTER_AREA,
           'cubic': cv2.INTER_CUBIC, 'lanczos': cv2.INTER_LANCZOS4}


def interp(config):
    return _INTERP[getattr(config, 'interpolation', 'linear')]


# --------------------------------------------------------------------------- #
# Discovery and grouping
# --------------------------------------------------------------------------- #
def discover_images(root):
    """ImageFolder-compatible scan. Returns (rel_paths, labels, class_names)."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f'Dataset root not found: {root}')
    class_names = sorted(d for d in os.listdir(root)
                         if os.path.isdir(os.path.join(root, d)))
    if not class_names:
        raise RuntimeError(f'No class subdirectories under {root}')

    rel_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(root, cls)
        for fn in sorted(os.listdir(cls_dir)):
            if fn.lower().endswith(IMG_EXT):
                rel_paths.append(f'{cls}/{fn}')
                labels.append(idx)
    return rel_paths, labels, class_names


def group_key(rel_path, block_size):
    """Contiguous-block pseudo-slide id, or the file itself if unparseable."""
    cls, fn = rel_path.split('/', 1)
    stem = os.path.splitext(fn)[0]
    m = _SEQ_RE.match(stem)
    if not m or block_size <= 1:
        return f'{cls}/{stem}'
    prefix, num = m.group('prefix'), int(m.group('num'))
    return f'{cls}/{prefix}#{num // block_size}'


def group_stratum(rel_path):
    """The pool a group is split within: class + acquisition set + magnification."""
    cls, fn = rel_path.split('/', 1)
    m = _SEQ_RE.match(os.path.splitext(fn)[0])
    return f'{cls}/{m.group("prefix")}' if m else cls


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def make_splits(rel_paths, labels, class_names, val_frac, test_frac,
                seed, group_split='block', block_size=5, group_ids=None):
    block = group_split == 'block'
    bs = block_size if block else 1

    # stratum -> group -> [rel_path]
    strata = defaultdict(lambda: defaultdict(list))
    grouped = defaultdict(list)
    for rp in rel_paths:
        grouped[group_ids[rp] if group_ids else group_key(rp, bs)].append(rp)
    for group, paths in grouped.items():
        stratum = '|'.join(sorted({group_stratum(p) for p in paths}))
        strata[stratum][group].extend(paths)

    rng = np.random.RandomState(seed)
    out = {'train': [], 'val': [], 'test': []}

    for stratum in sorted(strata):
        groups = sorted(strata[stratum])
        rng.shuffle(groups)
        n = len(groups)
        # At least one group per split wherever the stratum is big enough.
        n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
        if n_test + n_val >= n:
            n_test = min(n_test, max(0, n - 2))
            n_val = min(n_val, max(0, n - 1 - n_test))
        assign = ([('test', g) for g in groups[:n_test]]
                  + [('val', g) for g in groups[n_test:n_test + n_val]]
                  + [('train', g) for g in groups[n_test + n_val:]])
        for split, g in assign:
            out[split].extend(sorted(strata[stratum][g]))

    for split in out:
        out[split] = sorted(out[split])

    label_of = dict(zip(rel_paths, labels))
    meta = {
        'classes': class_names,
        'group_split': group_split,
        'block_size': bs,
        'val_frac': val_frac,
        'test_frac': test_frac,
        'seed': seed,
        'counts': {
            s: {class_names[c]: n for c, n in
                sorted(Counter(label_of[p] for p in out[s]).items())}
            for s in ('train', 'val', 'test')
        },
    }
    return out, meta


def load_or_create_splits(config, verbose=True):
    """Load a verified manifest. Split creation is an explicit curation step."""
    payload, groups, provenance = verify_manifest(config.split_file, config.train_data_path, group_key)
    if is_detail(config):
        verify_rahman(config, provenance)
    meta = payload['meta']
    from cv_protocol import active as cv_active, VERSION
    if cv_active(config):
        if (meta.get('cv_version') != VERSION or meta.get('dataset') != config.cv_dataset
                or meta.get('fold') != config.cv_fold):
            raise RuntimeError('CV dataset/fold does not match the verified manifest.')
    elif meta.get('cv_version'):
        raise RuntimeError('CV manifests require the shared CV run configuration.')
    if meta['group_split'] != config.group_split or meta['block_size'] != config.block_size:
        raise RuntimeError('Grouping settings must match the curated manifest.')
    splits = {key: payload[key] for key in ('train', 'val', 'test')}
    classes = meta['classes']
    label_of = {p: classes.index(item['label']) for p, item in payload['inventory'].items()}
    config.data_provenance = provenance
    config.source_group_ids = groups
    if verbose:
        print(f'Verified curated split: {config.split_file}')
        print(f'  excluded source entries: {len(payload["exclusions"])}')
        for name, paths in splits.items():
            print(f'  {name}: {dict(Counter(classes[label_of[p]] for p in paths))}')
    return splits, [label_of[p] for p in splits['train']], classes, label_of


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def _tail():
    return [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]


def tissue_mask(image):
    """Approximate tissue mask from RGB image; no annotations required."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = ((saturation > 18) & (value < 245)).astype(np.uint8)
    if mask.mean() < 0.01:
        # Very pale stains can have low saturation; fall back to non-white pixels.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        mask = (gray < 240).astype(np.uint8)
    return mask


def _spatial_ops(config):
    size = config.image_size
    if getattr(config, 'crop_strategy', 'resize') == 'letterbox':
        return [A.LongestMaxSize(max_size=size, interpolation=interp(config), p=1.0),
                A.PadIfNeeded(min_height=size, min_width=size, position='center',
                              border_mode=cv2.BORDER_CONSTANT, fill=(255, 255, 255),
                              fill_mask=0, p=1.0)]
    if getattr(config, 'crop_strategy', 'resize') == 'resize':
        return [A.Resize(height=size, width=size, interpolation=interp(config), p=1.0)]
    if getattr(config, 'crop_strategy', 'tissue') == 'tissue':
        return [
            A.PadIfNeeded(min_height=size, min_width=size,
                          border_mode=cv2.BORDER_REFLECT_101),
            A.CropNonEmptyMaskIfExists(height=size, width=size, p=1.0),
        ]
    return [
        A.PadIfNeeded(min_height=size, min_width=size,
                      border_mode=cv2.BORDER_REFLECT_101),
        A.RandomCrop(height=size, width=size),
    ]


def _scale_aug_ops(config):
    mode = getattr(config, 'scale_aug', 'magnification')
    if mode == 'none':
        return []
    if mode == 'mild':
        return [A.RandomScale(scale_limit=(-0.25, 0.50),
                              interpolation=interp(config), p=0.5)]

    # Legacy apparent-scale presets. Dataset magnification labels alone do not
    # establish physical scale equivalence. Enlarging cached inputs changes
    # apparent object size but cannot recover optical detail.
    return [A.OneOf([
        A.NoOp(p=1.0),
        A.RandomScale(scale_limit=(-0.20, 0.35),
                      interpolation=interp(config), p=1.0),
        A.RandomScale(scale_limit=(1.50, 3.00),
                      interpolation=interp(config), p=1.0),
    ], p=0.55)]


def _quality_aug_ops(config):
    if getattr(config, 'quality_aug', 'none') == 'none':
        return []
    prob_scale = float(getattr(config, 'quality_aug_prob', 1.0))
    if prob_scale <= 0:
        return []
    p = lambda base: max(0.0, min(1.0, base * prob_scale))
    return [
        A.ImageCompression(quality_range=(45, 85), p=p(0.50)),
        A.GaussianBlur(blur_limit=(3, 3), p=p(0.20)),
        A.RandomBrightnessContrast(brightness_limit=0.12,
                                   contrast_limit=0.12, p=p(0.30)),
        A.GaussNoise(std_range=(0.01, 0.04), p=p(0.20)),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=8,
                             val_shift_limit=5, p=p(0.25)),
    ]


def build_train_transform(config):
    """
    `light` plus `--quality_aug low_quality` is the default and the one to
    report for the low-quality scanner-output study.

    The previous stack applied, to a 128px thumbnail, all of: GaussianBlur up to
    radius 7, GaussNoise at std 0.2, JPEG quality 50, CoarseDropout, elastic
    warp, +-45 rotation with black-filled corners, and two independent colour
    shifts. At that resolution a nucleus spans ~3px, so the augmentation was
    deleting the diagnostic signal rather than regularising it. It also filled
    rotation corners with constant black, which is a spurious cue the network can
    key on. Both are fixed here.

    `medium` and `heavy` are kept only so you can run labelled ablations.
    """
    light = _scale_aug_ops(config) + [
        *_spatial_ops(config),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ]
    if config.aug == 'light':
        return A.Compose(light + _quality_aug_ops(config) + _tail())

    if config.aug == 'medium':
        return A.Compose(light + [
            A.Affine(scale=(0.9, 1.1), rotate=(-20, 20), translate_percent=(-0.05, 0.05),
                     border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12,
                                 val_shift_limit=8, p=0.35),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.10),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.10),
        ] + _quality_aug_ops(config) + _tail())

    # heavy -- original "low-resource clinic simulation", ablation only
    return A.Compose([
        *_spatial_ops(config),
        A.Affine(scale=(0.7, 1.3), rotate=(-45, 45), translate_percent=(-0.1, 0.1),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ElasticTransform(alpha=30, sigma=6, p=0.2),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.5),
        A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(std_range=(0.05, 0.2), p=0.3),
        A.CoarseDropout(num_holes_range=(1, 5), hole_height_range=(8, 16),
                        hole_width_range=(8, 16), fill=0, p=0.2),
        A.ImageCompression(quality_range=(50, 85), p=0.4),
    ] + _quality_aug_ops(config) + _tail())


# Test-time degradations for the robustness table. Applied AFTER the geometric
# resize and BEFORE normalisation, so each row isolates one acquisition or
# transmission failure mode.
DEGRADATIONS = {
    'clean': [],
    'defocus_mild': [A.GaussianBlur(blur_limit=(3, 3), p=1.0)],
    'defocus': [A.GaussianBlur(blur_limit=(5, 9), p=1.0)],
    'defocus_severe': [A.GaussianBlur(blur_limit=(11, 13), p=1.0)],
    'sensor_noise': [A.GaussNoise(std_range=(0.05, 0.10), p=1.0)],
    'jpeg_q40': [A.ImageCompression(quality_range=(35, 45), p=1.0)],
    'jpeg_q70': [A.ImageCompression(quality_range=(65, 75), p=1.0)],
    'jpeg_q20': [A.ImageCompression(quality_range=(15, 25), p=1.0)],
    'stain_shift': [A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30,
                                         val_shift_limit=15, p=1.0)],
    'low_light': [A.RandomBrightnessContrast(brightness_limit=(-0.35, -0.20),
                                             contrast_limit=(-0.30, -0.15), p=1.0)],
    'downscale_4x': [A.Downscale(scale_range=(0.25, 0.25), p=1.0)],
    'combined_severe': [A.Downscale(scale_range=(0.5, 0.5), p=1.0),
                        A.GaussianBlur(blur_limit=(5, 7), p=1.0),
                        A.GaussNoise(std_range=(0.04, 0.08), p=1.0),
                        A.ImageCompression(quality_range=(20, 35), p=1.0)],
}


def build_eval_transform(config, degradation=None):
    """Evaluation transform.

    `center` is deterministic. `multiscale` is stochastic and intended for TTA
    in evaluate.py / quick_eval_seeds.py.
    """
    if is_detail(config):
        from detail_inputs import DetailTransform
        return DetailTransform(config, 'high', degradation=degradation,
                               stress_ops=DEGRADATIONS[degradation] if degradation else None)
    if is_spatial(config):
        return _build_shared_spatial_transform(config, 'high', degradation=degradation)
    if getattr(config, 'eval_aug', 'multiscale') == 'multiscale':
        ops = _scale_aug_ops(config) + [
            *_spatial_ops(config),
        ]
    else:
        ops = _spatial_ops(config)
    if degradation:
        ops += DEGRADATIONS[degradation]
    return A.Compose(ops + _tail())


def build_val_transform(config):
    """Deterministic validation transform for stable checkpoint selection."""
    if is_spatial(config) or is_detail(config):
        return build_quality_transform(config, 'high')
    return A.Compose(_spatial_ops(config) + _tail())


class SharedSpatialTransform:
    """Keep acquisition randomness independent of the final model-input policy."""
    def __init__(self, preparation, output):
        self.preparation, self.output = preparation, output

    def set_random_seed(self, seed):
        self.preparation.set_random_seed(seed)
        self.output.set_random_seed(seed)

    def __call__(self, **kwargs):
        return self.output(**self.preparation(**kwargs))


def _build_shared_spatial_transform(config, quality, training=False, degradation=None):
    # Same whole-field acquisition pixels and corruptions for all three arms.
    ops = [A.LongestMaxSize(max_size=SOURCE_CANVAS, interpolation=interp(config), p=1.0)]
    if training:
        ops += [A.HorizontalFlip(p=.5), A.VerticalFlip(p=.5), A.RandomRotate90(p=.5)]
    if degradation:
        ops += DEGRADATIONS[degradation]
    elif quality == 'low':
        ops += [A.ImageCompression(quality_range=(45, 85), p=1.0),
                A.GaussianBlur(blur_limit=(3, 3), p=.5),
                A.GaussNoise(std_range=(.01, .04), p=.5),
                A.RandomBrightnessContrast(brightness_limit=.12, contrast_limit=.12, p=.5),
                A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=8, val_shift_limit=5, p=.5)]
    seed = config.seed if training else config.quality_eval_seed
    return SharedSpatialTransform(A.Compose(ops, seed=seed),
                                  A.Compose(_spatial_ops(config) + _tail(), seed=seed))


def build_quality_transform(config, quality, training=False):
    """Paired views at the same input size; reference evaluation stays uncorrupted.

    Legacy evaluation uses profile v1; the spatial experiment has its own
    shared512_v1 acquisition stage. The optional training-only profile v2
    expands appearance variation in both pools and scanner effects in the low
    pool. These are simulations, not calibrated physical scanner measurements.
    """
    if quality not in ('high', 'low'):
        raise ValueError(f'Unknown quality: {quality}')
    if is_detail(config):
        from detail_inputs import DetailTransform
        return DetailTransform(config, quality, training)
    if is_spatial(config):
        return _build_shared_spatial_transform(config, quality, training)
    ops = _spatial_ops(config)
    if training:
        ops += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    broader = training and getattr(config, 'appearance_profile', 'none') == 'appearance_v2'
    if broader:
        # Same policy for both diagnoses and both view pools. Forty percent of
        # high-pool accesses retain geometry-only augmentation. Choose one wider
        # appearance change to limit compounded colour/exposure distortion.
        ops += [A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.20, p=1.0),
            A.RandomGamma(gamma_limit=(70, 140), p=1.0),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=1.0),
            A.RGBShift(r_shift_limit=12, g_shift_limit=12, b_shift_limit=12, p=1.0),
        ], p=0.6)]
    if quality == 'low':
        ops += [
            A.ImageCompression(quality_range=(40, 95) if broader else (45, 85), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5) if broader else (3, 3), p=0.5),
            A.GaussNoise(std_range=(0.005, 0.05) if broader else (0.01, 0.04), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=8, val_shift_limit=5, p=0.5),
        ]
    pipeline = A.Compose(ops + _tail(), seed=config.seed if training else config.quality_eval_seed)
    return quality_streams(pipeline, config, quality)


def quality_streams(pipeline, config, condition):
    """Annotate CV transforms for reproducible, per-image evaluation."""
    if getattr(config, 'cv_dataset', None) in ('alexandria', 'orchid'):
        pipeline.quality_namespace = (config.cv_dataset, condition)
    return pipeline


def seed_operations(pipeline, *key):
    """Compose.set_random_seed broadcasts one seed. Split it by operation instead."""
    prefix = json.dumps(['quality-v2', *key], separators=(',', ':')).encode()
    seen = Counter()
    for op in pipeline.transforms:
        name = type(op).__name__
        suffix = f':{name}:{seen[name]}'.encode()
        seen[name] += 1
        op.set_random_seed(int.from_bytes(hashlib.sha256(prefix + suffix).digest()[:8], 'little'))


class PairedQualityDataset(Dataset):
    """Two training views per source; splitting happens before this expansion."""
    def __init__(self, high, low):
        if high.rel_paths != low.rel_paths or high.labels != low.labels:
            raise ValueError('Quality views must use identical source images and labels.')
        self.high, self.low = high, low
        self.targets = high.targets + low.targets
        self.rel_paths = high.rel_paths + low.rel_paths

    def __len__(self):
        return len(self.high) + len(self.low)

    def __getitem__(self, index):
        return self.high[index] if index < len(self.high) else self.low[index - len(self.high)]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class PathImageDataset(Dataset):
    """Loads by explicit relative path, preferring the pre-resized cache."""

    def __init__(self, root, rel_paths, labels, transform, cache_root=None, fixed_seed=None):
        self.root = root
        self.cache_root = cache_root or None
        self.rel_paths = list(rel_paths)
        self.labels = list(labels)
        self.transform = transform
        self.targets = self.labels          # torchvision-compatible alias
        self.fixed_seed = fixed_seed

    def __len__(self):
        return len(self.rel_paths)

    def resolve(self, rel):
        if self.cache_root:
            cached = os.path.join(self.cache_root, os.path.splitext(rel)[0] + '.jpg')
            if os.path.exists(cached):
                return cached
        return os.path.join(self.root, rel)

    def __getitem__(self, index):
        with Image.open(self.resolve(self.rel_paths[index])) as im:
            image = np.array(im.convert('RGB'))
        if self.fixed_seed is not None:
            # Stable across workers, epochs, models and subsets; independent of training seed.
            namespace = getattr(self.transform, 'quality_namespace', None)
            if namespace:
                seed_operations(self.transform, 'eval', *namespace, self.fixed_seed,
                                str(self.rel_paths[index]))
            else:
                key = f'{self.fixed_seed}:{self.rel_paths[index]}'.encode('utf-8')
                seed = int.from_bytes(hashlib.sha256(key).digest()[:4], 'little')
                self.transform.set_random_seed(seed)
        transformed = self.transform(image=image, mask=tissue_mask(image))
        return transformed['image'], self.labels[index]


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def magnification_of(path):
    matches = re.findall(r'(?:^|_)(100x|400x)(?=_|\.)', os.path.basename(path).lower())
    if len(matches) != 1:
        raise ValueError(f'Expected one explicit 100x/400x magnification in filename: {path}')
    return matches[0]


def _balanced_sampler(labels, seed, num_classes, rel_paths=None):
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1)
    sample_weights = 1.0 / counts[labels]
    if rel_paths is not None:
        if len(rel_paths) != len(labels):
            raise ValueError('Sampling paths and labels must align.')
        strata = [(int(label), magnification_of(path)) for label, path in zip(labels, rel_paths)]
        stratum_counts = Counter(strata)
        expected = {(c, mag) for c in range(num_classes) for mag in ('100x', '400x')}
        if set(stratum_counts) != expected:
            raise ValueError('Magnification balancing requires both magnifications in every class.')
        sample_weights = np.array([1.0 / stratum_counts[key] for key in strata])

    import torch
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        # Match the class-balanced baseline's epoch length for every variant.
        num_samples=int(counts.max() * num_classes),
        replacement=True,
        generator=generator,
    )


def seed_worker(worker_id):
    """Give each training worker its own reproducible augmentation stream."""
    import random
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    ds = torch.utils.data.get_worker_info().dataset
    views = (ds.high, ds.low) if isinstance(ds, PairedQualityDataset) else (ds,)
    for offset, view in enumerate(views):
        view.transform.set_random_seed((seed + offset) % (2 ** 32))


def _loader(dataset, config, shuffle, batch_size=None, sampler=None):
    import torch
    workers = max(0, config.num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size or config.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config.seed),
        worker_init_fn=seed_worker,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def get_dataloaders(config, verbose=True):
    splits, train_labels, class_names, label_of = load_or_create_splits(config, verbose)
    cache = config.cache_root or None
    if cache and not os.path.isdir(cache) and verbose:
        print(f'  ! cache dir {cache} not found -- reading originals. '
              f'Run `python prepare_cache.py` first; it is a large speedup.')

    train_ds = PathImageDataset(config.train_data_path, splits['train'], train_labels,
                                build_train_transform(config), cache)
    if config.quality_mode == 'paired':
        high = PathImageDataset(config.train_data_path, splits['train'], train_labels,
                               build_quality_transform(config, 'high', training=True))
        low = PathImageDataset(config.train_data_path, splits['train'], train_labels,
                              build_quality_transform(config,
                                  'high' if getattr(config, 'cv_arm', '') == 'reference' else 'low',
                                  training=True))
        train_ds = PairedQualityDataset(high, low)
        train_labels = train_ds.targets
        if verbose:
            pools = ('two reference-quality view pools' if getattr(config, 'cv_arm', '') == 'reference'
                     else 'equal reference/low-quality view pools')
            print(f'  paired training: {pools}; '
                  f'appearance profile={config.appearance_profile}; '
                  f'validation/test quality profile={quality_profile(config)}')
    val_ds = PathImageDataset(config.train_data_path, splits['val'],
                              [label_of[p] for p in splits['val']],
                              build_val_transform(config), cache)
    test_ds = PathImageDataset(config.train_data_path, splits['test'],
                               [label_of[p] for p in splits['test']],
                               build_eval_transform(config), cache)

    train_sampler = None
    if config.train_sampler == 'balanced_groups':
        import torch
        from cv_data import sampling_weights
        weights = sampling_weights(train_ds.rel_paths, train_labels, config.source_group_ids)
        train_sampler = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double), 2 * len(splits['train']), replacement=True,
            generator=torch.Generator().manual_seed(config.seed))
        if verbose:
            print(f'  train sampler: balanced_groups ({len(train_sampler)} draws/epoch; '
                  'equal class and group-within-class exposure in expectation)')
    if getattr(config, 'train_sampler', 'shuffle') in ('balanced', 'balanced_magnification'):
        paths = train_ds.rel_paths if config.train_sampler == 'balanced_magnification' else None
        train_sampler = _balanced_sampler(train_labels, config.seed, len(class_names), paths)
        if verbose:
            counts = Counter(train_labels)
            target = max(counts.values()) * len(class_names)
            print(f'  train sampler: {config.train_sampler} replacement sampling '
                  f'({target} samples/epoch, expected equal class exposure)')
    config.training_budget = {'source_images': len(splits['train']),
                              'samples_per_epoch': len(train_sampler) if train_sampler is not None else len(train_ds),
                              'epochs': config.num_epochs}
    if verbose:
        for cls in class_names:
            paths = [p for p in splits['train'] if p.startswith(cls + '/')]
            groups = {config.source_group_ids[p] for p in paths}
            mags = Counter('100x' if '100x' in p.lower() else '400x' if '400x' in p.lower() else 'unknown' for p in paths)
            print(f'  source coverage {cls}: {len(paths)} images, {len(groups)} acquisition groups, {dict(mags)}')

    return (_loader(train_ds, config, True, sampler=train_sampler),
            _loader(val_ds, config, False),
            _loader(test_ds, config, False),
            class_names)


def get_internal_loader(config, split='test', degradation=None, verbose=False, quality=None):
    """A single persisted split, optionally under a test-time degradation.

    evaluate.py uses this instead of re-deriving the split, so the held-out set
    is exactly the one training never saw.
    """
    splits, _train_labels, class_names, label_of = load_or_create_splits(config, verbose)
    rel = splits[split]
    transform = (build_quality_transform(config, quality) if quality else
                 build_eval_transform(config, degradation))
    ds = PathImageDataset(config.train_data_path, rel, [label_of[p] for p in rel],
                          transform, config.cache_root or None,
                          fixed_seed=config.quality_eval_seed if quality or degradation else None)
    ds.groups = [config.source_group_ids[p] for p in rel]
    return _loader(ds, config, False), class_names


def get_external_test_loader(config, dataset_path, degradation=None, quality=None):
    rel_paths, labels, class_names = discover_images(dataset_path)
    cache = None
    if config.external_cache_root:
        candidate = os.path.join(config.external_cache_root,
                                 os.path.basename(os.path.normpath(dataset_path)))
        cache = candidate if os.path.isdir(candidate) else None
    transform = (build_quality_transform(config, quality) if quality else
                 build_eval_transform(config, degradation))
    ds = PathImageDataset(dataset_path, rel_paths, labels, transform, cache,
                          fixed_seed=config.quality_eval_seed if quality or degradation else None)
    return _loader(ds, config, False), class_names
