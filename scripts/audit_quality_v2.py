"""Replay augmentation decisions without fitting or decoding evaluation images."""
import json
import sys
from pathlib import Path
import numpy as np
import albumentations as A
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cv_evaluate import transform, corruption_seed
from cv_protocol import arguments
from config import get_config
from data_loader import seed_operations
from quality_pairing import epoch_seed, pair_loader


def summary(samples, width):
    array = np.asarray(samples)
    flags = array[:, :width].astype(int)
    hist = np.bincount(flags @ (2 ** np.arange(width)[::-1]), minlength=2**width)
    corr = np.corrcoef(array.T)
    maximum = np.max(np.abs(corr - np.eye(len(corr))))
    freq = flags.mean(axis=0)
    if (hist.min() == 0 or not maximum < .17 or np.max(abs(freq-.5)) > .10):
        raise RuntimeError(f'Unexpected dependence or missing patterns: {hist}, {corr}')
    return dict(n=len(flags), counts=hist.tolist(), rates=freq.round(5).tolist(),
                max_abs_corr=round(float(maximum), 5))


def gates(pipeline, *key):
    seed_operations(pipeline, *key)
    flags = [op.should_apply() for op in pipeline.transforms if op.p == .5]
    jpeg = next(op for op in pipeline.transforms if isinstance(op, A.ImageCompression))
    return [*flags, jpeg.get_params()['quality']]


def audit(ds):
    training, geometry, val, test = [], [], [], []
    for fold in range(1, 4):
        cfg = get_config(arguments(ds, fold, 'mixed', 1))
        m = json.loads((ROOT/cfg.split_file).read_bytes())
        cfg.source_group_ids = m['group_ids']
        paths = m['train']
        labels = [int(m['inventory'][p]['label']=='OSCC') for p in paths]
        for seed in (1, 2, 3):
            e = epoch_seed(seed, 1)
            loader = pair_loader(cfg, paths, labels, e)
            for draw, idx in loader.sampler:
                key = ('train', ds, e, paths[idx], draw)
                training.append(gates(loader.dataset.low, *key, 'low'))
                geo = loader.dataset.geometry
                seed_operations(geo, *key, 'geometry')
                geometry.append([op.should_apply() for op in geo.transforms if op.p == .5])
        pipeline = transform(cfg, 'low')
        for part, dest, repeats in [('val',val,1), ('test',test,3)]:
            for r in range(repeats):
                for path in m[part]:
                    dest.append(gates(pipeline,'eval',*pipeline.quality_namespace,
                                      corruption_seed(cfg,'low',r),path))
    return dict(training_epoch1=summary(training,4), geometry=summary(geometry,3),
                validation=summary(val,4), test=summary(test,4))


if __name__ == '__main__':
    if A.__version__ != '2.0.8':
        raise RuntimeError('Use the pinned Albumentations 2.0.8 environment')
    for ds in sys.argv[1:] or ['alexandria','orchid']:
        print(json.dumps({ds:audit(ds)}), flush=True)
