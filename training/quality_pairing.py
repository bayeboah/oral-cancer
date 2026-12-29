"""Aligned reference/degraded pairs and a two-view Jensen-Shannon objective."""
import hashlib
import math
from pathlib import Path

import albumentations as A
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from cv_data import sampling_weights
from data_loader import _spatial_ops, build_quality_transform, seed_operations


def epoch_seed(seed, epoch):
    value = f'quality_consistency_pilot_v1:{seed}:{epoch}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], 'little')


class AlignedQualityPairs(Dataset):
    """One source decode, shared geometry, then independent quality processing."""
    def __init__(self, config, paths, labels, seed, reference_only=False):
        self.dataset = getattr(config, 'cv_dataset', None)
        self.epoch_key = seed
        self.root = Path(config.train_data_path)
        self.rel_paths, self.targets = list(paths), list(labels)
        self.geometry = A.Compose(_spatial_ops(config) + [
            A.HorizontalFlip(p=.5), A.VerticalFlip(p=.5), A.RandomRotate90(p=.5)])
        # training=False suppresses a second geometry draw. Corruptions remain stochastic.
        # Resizing an already-256px image here is a no-op; normalization happens once.
        self.high = build_quality_transform(config, 'high', training=False)
        self.low = None if reference_only else build_quality_transform(config, 'low', training=False)

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, index):
        # Draw number is assigned before dispatch to workers. Replacement draws
        # of one source receive fresh transforms regardless of worker scheduling.
        draw, index = index if isinstance(index, tuple) else (index, index)
        key = ('train', self.dataset, self.epoch_key, str(self.rel_paths[index]), draw)
        seed_operations(self.geometry, *key, 'geometry')
        with Image.open(self.root / self.rel_paths[index]) as source:
            pixels = np.array(source.convert('RGB'))
        pixels = self.geometry(image=pixels)['image']
        high = self.high(image=pixels)['image']
        if self.low is None:
            return high.unsqueeze(0), self.targets[index]
        seed_operations(self.low, *key, 'low')
        low = self.low(image=pixels)['image']
        return torch.stack((high, low)), self.targets[index]


class DrawSampler(WeightedRandomSampler):
    def __iter__(self):
        return enumerate(super().__iter__())


def pair_loader(config, paths, labels, seed, pairs_per_batch=8, *, reference_only=False):
    dataset = AlignedQualityPairs(config, paths, labels, seed, reference_only)
    weights = sampling_weights(paths, labels, config.source_group_ids)
    sampler = DrawSampler(torch.tensor(weights, dtype=torch.double), len(paths),
                                    replacement=True, generator=torch.Generator().manual_seed(seed))
    # A fresh deterministic stream per epoch supports epoch-boundary resume, including workers.
    return DataLoader(dataset, batch_size=pairs_per_batch, sampler=sampler,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed), drop_last=False)


def pair_objective(logits, labels, coefficient):
    """Mean CE over both views + coefficient * mean JSD (natural-log units).

    Logits have shape [sources, 2, classes]. Neither view is detached or treated
    as an infallible teacher. Calculations stay in FP32 under bf16 autocast.
    """
    if logits.ndim != 3 or logits.shape[1] != 2 or logits.shape[0] != len(labels):
        raise ValueError('Expected aligned [source, two views, class] logits and source labels.')
    if coefficient < 0 or not math.isfinite(coefficient):
        raise ValueError('Consistency coefficient must be finite and nonnegative.')
    logits = logits.float()
    ce = F.cross_entropy(logits.flatten(0, 1), labels.repeat_interleave(2))
    log_p = F.log_softmax(logits, dim=-1)
    log_m = torch.logsumexp(log_p, dim=1, keepdim=True) - math.log(2)
    js = (log_p.exp() * (log_p - log_m)).sum(-1).mean().clamp_min(0)
    return ce + coefficient * js, ce, js
