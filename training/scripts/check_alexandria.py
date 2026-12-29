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
from cv_evaluate import transform, corruption_seed, conditions
from data_loader import load_or_create_splits, PathImageDataset
from quality_pairing import pair_loader, pair_objective
from model.context_net import MultiStreamWaveletNetContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['alexandria','orchid'], default='alexandria')
    parser.add_argument('--root')
    args = parser.parse_args()
    torch.set_num_threads(1)
    flags = ['--dataset', args.dataset, '--workers', '0']
    if args.root:
        flags += ['--data-root', args.root]
    opts = study.parse_args(['show', *flags])
    study.manifests_for(opts)
    cfg = study.config_for(opts)
    splits, labels, _, _ = load_or_create_splits(cfg)
    batch, y = next(iter(pair_loader(cfg, splits['train'], labels, 2026, pairs_per_batch=2)))
    if tuple(batch.shape) != (2, 2, 3, 256, 256) or not torch.isfinite(batch).all():
        raise RuntimeError('Unexpected paired batch')
    control, cy = next(iter(pair_loader(cfg, splits['train'], labels, 2026,
                                        pairs_per_batch=2, reference_only=True)))
    if not torch.equal(control, batch[:, :1]) or not torch.equal(cy, y):
        raise RuntimeError('Reference control and paired sources differ')
    for condition, r in conditions():
        ds = PathImageDataset(cfg.train_data_path, splits['train'][:1], labels[:1],
                              transform(cfg, condition), fixed_seed=corruption_seed(cfg,condition,r))
        x = ds[0][0]
        if not torch.isfinite(x).all() or not torch.equal(x, ds[0][0]):
            raise RuntimeError(condition)
    print('28 deterministic views OK', args.dataset)
    with torch.enable_grad():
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
            views = control if name == 'reference_only' else batch
            logits = model.train()(views.flatten(0, 1)).reshape(2, views.size(1), 2)
            loss = (pair_objective(logits,y,.1) if name == 'proposed'
                    else extension.training_objective(name, logits, y))[0]
            loss.backward()
            if not torch.isfinite(loss) or not all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters() if p.requires_grad):
                raise RuntimeError(name)
            print('CPU loss and gradients OK', args.dataset, name)


if __name__ == '__main__':
    main()
