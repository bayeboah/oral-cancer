"""Run one frozen dataset/arm/fold/seed job; no implicit external evaluation."""
import argparse
import json
from pathlib import Path

from config import get_config
from cv_protocol import DATASETS, ARMS, FOLDS, SEEDS, arguments, job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'evaluate', 'benchmark', 'show'])
    parser.add_argument('--task', type=int, choices=range(1, 37), help='Slurm array index, instead of individual selectors.')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--fold', type=int, choices=FOLDS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--manifests', default='cv_manifests_v1')
    parser.add_argument('--runs', default='cv_runs_v1')
    parser.add_argument('--data-root', help='Override location only; manifest hashes still must match.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--benchmark-repeats', type=int, default=100)
    args = parser.parse_args()
    selectors = (args.dataset, args.arm, args.fold, args.seed)
    if args.task:
        if any(x is not None for x in selectors):
            parser.error('Use --task OR dataset/arm/fold/seed, not both.')
        args.dataset, args.arm, args.fold, args.seed = job(args.task)
    elif any(x is None for x in selectors):
        parser.error('Provide --task or all of dataset/arm/fold/seed.')
    argv = arguments(args.dataset, args.fold, args.arm, args.seed, args.manifests, args.runs, args.workers)
    if args.data_root:
        argv.append('--train_data_path=' + args.data_root)
    config = get_config(argv)
    if args.action == 'show':
        print(json.dumps(vars(config), indent=2))
    elif args.action == 'train':
        if Path(config.checkpoint_path).exists() or Path(config.history_path).exists():
            raise RuntimeError('Existing training output: choose a new --runs directory; training is not silently restarted.')
        Path(config.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        import train
        train.main(argv)
    else:
        from cv_evaluate import evaluate, benchmark
        if args.action == 'evaluate':
            evaluate(config)
        else:
            benchmark(config, args.benchmark_repeats)


if __name__ == '__main__':
    main()
