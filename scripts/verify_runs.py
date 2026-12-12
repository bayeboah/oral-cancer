"""Verify completed local run identities without training or evaluating images."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['alexandria', 'orchid'])
    parser.add_argument('--runs', default='context_study_runs_v1')
    parser.add_argument('--manifests', default='cv_manifests_v1')
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error('Run from the repository root so relative paths match the study.')
    import context_study as study
    verified = []
    for dataset in ([args.dataset] if args.dataset else ['alexandria', 'orchid']):
        options = study.parse_args(['show', '--dataset', dataset, '--runs', args.runs,
                                    '--manifests', args.manifests])
        manifests = study.manifests_for(options)
        for fold in (1, 2, 3):
            for seed in (1, 2, 3):
                options.fold, options.seed = fold, seed
                study.verify_run(options, payload=manifests[fold])
                verified.append(f'{dataset}/f{fold}/s{seed}')
    print(json.dumps({'verified_run_identities': verified, 'count': len(verified)}, indent=2))


if __name__ == '__main__':
    main()
