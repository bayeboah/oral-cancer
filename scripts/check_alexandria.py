"""CPU preflight on a real training batch. No fitting or test predictions."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import torch
import context_study as study
import q1_extension as extension
from cv_evaluate import transform
from data_loader import load_or_create_splits, PathImageDataset
from quality_pairing import pair_loader, pair_objective
from model.context_net import MultiStreamWaveletNetContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/alexandria')
    args = parser.parse_args()
    torch.set_num_threads(1)
    flags = ['--dataset', 'alexandria', '--data-root', args.root, '--workers', '0']
    opts = study.parse_args(['show', *flags])
    study.manifests_for(opts)
    cfg = study.config_for(opts)
    splits, labels, _, _ = load_or_create_splits(cfg)
    batch, y = next(iter(pair_loader(cfg, splits['train'], labels, 2026, pairs_per_batch=2)))
    if tuple(batch.shape) != (2, 2, 3, 256, 256) or not torch.isfinite(batch).all():
        raise RuntimeError('Unexpected paired batch')
    for condition in ('reference', 'low', 'low_light'):
        ds = PathImageDataset(cfg.train_data_path, splits['train'][:1], labels[:1],
                              transform(cfg, condition), fixed_seed=2026)
        if not torch.isfinite(ds[0][0]).all():
            raise RuntimeError(condition)
    with torch.inference_mode():
        for name in ['proposed', *extension.EXPERIMENTS]:
            if name == 'proposed':
                model = MultiStreamWaveletNetContext(in_channels=3, embed_dim=128, num_classes=2, dropout=.2)
            else:
                exp = extension.parse_args(['train', '--experiment', name, *flags])
                config = extension.config_for(exp)
                if (Path(cfg.split_file).resolve() != Path(config.split_file).resolve()
                        or cfg.train_data_path != config.train_data_path):
                    raise RuntimeError('Mismatched experiment sources')
                model = extension.build_model(name)
            logits = model.eval()(batch.flatten(0, 1))
            if logits.shape != (4, 2) or not torch.isfinite(pair_objective(logits.reshape(2, 2, 2), y, .1)[0]):
                raise RuntimeError(name)
            print('CPU forward OK', name)


if __name__ == '__main__':
    main()
