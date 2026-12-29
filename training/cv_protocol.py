"""Shared, versioned within-dataset reference/low-quality CV protocol."""
from pathlib import Path

VERSION = 'two_dataset_cv_v1'
DATASETS = {'alexandria': 'data/alexandria', 'orchid': 'data/processed_train'}
# Historical manifests remain accessible only by explicit selection.
LEGACY = {'rahman': 'data/processed_eval/Rahman_Full'}
ARMS = ('reference', 'mixed')
FOLDS = (1, 2, 3)
SEEDS = (1, 2, 3)
REALIZATIONS = 3
CONDITIONS = ('reference', 'low', 'mild', 'moderate', 'severe',
              'blur', 'noise', 'jpeg', 'low_light', 'colour')


def job(task):
    if task not in range(1, 37):
        raise ValueError('CV array task must be 1-36.')
    index = task - 1
    return (tuple(DATASETS)[index // 18], ARMS[(index % 18) // 9],
            (index % 9) // 3 + 1, index % 3 + 1)


def active(config):
    return bool(getattr(config, 'cv_dataset', ''))


def errors(config):
    required = dict(quality_mode='paired', appearance_profile='none',
                    spatial_protocol='source_v1', detail_protocol='none', experiment_id='',
                    train_sampler='balanced_groups', class_weighting='none', loss='ce',
                    label_smoothing=0.0, aug='light', scale_aug='none', crop_strategy='resize',
                    image_size=256, interpolation='area', cache_root='', external_cache_root='',
                    eval_aug='center', n_eval_crops=1, quality_eval_seed=2026,
                    embed_dim=128, dropout=0.2, in_channels=3, num_classes=2,
                    batch_size=16, num_epochs=150, no_early_stopping=True,
                    optimizer='adamw', learning_rate=3e-4, weight_decay=1e-4,
                    scheduler='cosine', monitor='auc', skip_operating_point=True,
                    threshold_mode='default_only', group_split='case_overlap' if config.cv_dataset == 'alexandria' else 'block',
                    block_size=1 if config.cv_dataset == 'alexandria' else 5)
    result = [f'{key} must be {value!r}' for key, value in required.items()
              if getattr(config, key, None) != value]
    if config.cv_fold not in FOLDS or config.seed not in SEEDS or config.cv_arm not in ARMS:
        result.append('CV requires fold 1-3, initialization seed 1-3, and reference/mixed arm')
    return result


def spec(config):
    from data_integrity import file_hash
    root = Path(__file__).resolve().parent
    files = ('cv_protocol.py', 'cv_data.py', 'alexandria.py', 'cv_run.py', 'cv_evaluate.py', 'config.py',
             'data_loader.py', 'data_integrity.py', 'train.py', 'model/__init__.py',
             'model/MBC.py', 'metrics.py')
    return {'version': VERSION, 'dataset': config.cv_dataset, 'fold': config.cv_fold,
            'arm': config.cv_arm, 'seed': config.seed, 'amp_requested': config.amp,
            'selection': 'mean_reference_low_validation_auc', 'threshold': 0.5,
            'draws_per_epoch': '2 * retained training sources',
            'sampling': 'equal class, then group within class, then image, then quality pool',
            'evaluation_realizations': REALIZATIONS, 'conditions': list(CONDITIONS),
            'implementation': {name: file_hash(root / name) for name in files}}


def arguments(dataset, fold, arm, seed, manifests='cv_manifests_v1', runs='cv_runs_v1', workers=4):
    directory = Path(runs) / dataset / arm / f'f{fold}' / f's{seed}'
    pairs = dict(cv_dataset=dataset, cv_fold=fold, cv_arm=arm, seed=seed,
                 train_data_path=(DATASETS | LEGACY)[dataset],
                 split_file=str(Path(manifests) / dataset / f'fold{fold}.json'),
                 cache_root='', external_cache_root='',
                 group_split='case_overlap' if dataset == 'alexandria' else 'block',
                 block_size=1 if dataset == 'alexandria' else 5,
                 image_size=256, interpolation='area', crop_strategy='resize',
                 quality_mode='paired', quality_eval_seed=2026, scale_aug='none', aug='light',
                 eval_aug='center', n_eval_crops=1, train_sampler='balanced_groups',
                 class_weighting='none', loss='ce', label_smoothing=0,
                 embed_dim=128, batch_size=16, dropout=0.2, num_epochs=150,
                 optimizer='adamw', learning_rate=3e-4, weight_decay=1e-4,
                 scheduler='cosine', monitor='auc', threshold_mode='default_only',
                 num_workers=workers, checkpoint_path=str(directory / 'best_model.pth'),
                 history_path=str(directory / 'training_history.csv'), out_dir=str(directory / 'results'))
    return [f'--{key}={value}' for key, value in pairs.items()] + [
        '--amp', '--no_early_stopping', '--skip_operating_point', '--skip_explanations', '--skip_tsne']
