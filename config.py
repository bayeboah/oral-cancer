import argparse
from spatial_protocol import SPATIAL_ARMS, is_spatial, spatial_errors
from detail_protocol import DETAIL_ARMS, is_detail, detail_errors


def get_config(argv=None):
    parser = argparse.ArgumentParser(
        description="Lightweight Explainable AI for OSCC Diagnosis"
    )

    # ------------------------------------------------------------------ data
    parser.add_argument('--train_data_path', type=str, default='data/processed_train',
                        help='Root ImageFolder of the internal dataset (class subfolders).')
    parser.add_argument('--external_test_paths', type=str, nargs='+',
                        default=['data/processed_eval/NDB_UFES', 'data/processed_eval/Rahman_Full'],
                        help='One or more external test ImageFolder roots.')

    # Pre-resized cache (built by prepare_cache.py). Decoding 2-3 MB JPEGs every
    # epoch starves the GPU; the cache removes that entirely.
    parser.add_argument('--cache_root', type=str, default='data/cache',
                        help='Cache dir mirroring --train_data_path. Empty string disables.')
    parser.add_argument('--external_cache_root', type=str, default='data/cache_eval',
                        help='Cache dir mirroring the external roots. Empty string disables.')
    parser.add_argument('--cache_size', type=int, default=256,
                        help='Short-side px of cached images. Must be >= image_size. '
                             'The default intentionally stores low-resolution 256px '
                             'scanner-like copies for the main pipeline.')
    parser.add_argument('--interpolation', type=str, default='area',
                        choices=['linear', 'area', 'cubic', 'lanczos'],
                        help="Filter used when resizing. 'linear' (cv2 INTER_LINEAR, the "
                             "albumentations default) is a 2x2 kernel: downsampling a "
                             "1536px image straight to 256 with it aliases badly, and what "
                             "aliases depends on the source's high-frequency content -- i.e. "
                             "on the cohort's compression signature. 'area' (INTER_AREA) is "
                             "properly anti-aliased for downscaling. Use this to separate "
                             "the anti-aliasing effect from the cache's other changes "
                             "(uniform re-encode, fixed intermediate size).")

    # ----------------------------------------------------------------- split
    parser.add_argument('--split_file', type=str, default='splits.json',
                        help='Existing content-verified split manifest. Prepare explicitly '
                             'with prepare_curated_splits.py before training or evaluation.')
    parser.add_argument('--val_frac', type=float, default=0.2)
    parser.add_argument('--test_frac', type=float, default=0.1)
    parser.add_argument('--group_split', type=str, default='block',
                        choices=['block', 'none', 'case_overlap'],
                        help="'block': split at the level of contiguous runs of consecutively "
                             "numbered acquisitions within each (set, class, magnification) "
                             "group, so near-duplicate fields cannot straddle splits. "
                             "'none': plain stratified per-image split.")
    parser.add_argument('--block_size', type=int, default=5,
                        help='Images per pseudo-slide block when --group_split block.')

    # ----------------------------------------------------------------- model
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--in_channels', type=int, default=3)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--embed_dim', type=int, default=64,
                        help='Channel width of all three streams. 64 gives ~67k trainable '
                             'parameters, which underfits: training balanced accuracy '
                             'plateaus below validation. Try 96 or 128. Must match between '
                             'train.py and evaluate.py -- evaluate.py reads it back from the '
                             'checkpoint automatically.')

    # -------------------------------------------------------------- training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='AdamW learning rate for the main low-quality scanner pipeline.')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['onecycle', 'cosine', 'plateau', 'none'],
                        help="Learning-rate scheduler. 'cosine' is the main-pipeline default. "
                             "'onecycle' keeps the previous per-batch "
                             "schedule, 'cosine' uses per-epoch cosine decay, 'plateau' reduces "
                             "LR from validation loss once per epoch, and 'none' keeps LR fixed.")
    parser.add_argument('--plateau_factor', type=float, default=0.5,
                        help='LR multiplier for --scheduler plateau.')
    parser.add_argument('--plateau_patience', type=int, default=5,
                        help='Epochs without validation-loss improvement before plateau LR decay.')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--loss', type=str, default='ce',
                        choices=['ce', 'focal'],
                        help="'ce' uses weighted CrossEntropyLoss and is the cleaner "
                             "baseline to test external generalization. 'focal' keeps "
                             "the hard-example-focused loss for ablation.")
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma. Ignored when --loss ce.')
    parser.add_argument('--optimizer', type=str, default='adamw',
                        choices=['adamw', 'sam'],
                        help="'adamw' is the main-pipeline default. 'sam' keeps the "
                             "previous SAM+AdamW optimizer for ablation only.")
    parser.add_argument('--sam_rho', type=float, default=0.05,
                        help='SAM perturbation radius. Ignored unless --optimizer sam.')
    parser.add_argument('--class_weighting', type=str, default='sqrt_inverse',
                        choices=['inverse', 'sqrt_inverse', 'none', 'cancer_emphasis'],
                        help='Loss reweighting for the class imbalance. sqrt_inverse is '
                             'a gentler default than full inverse weighting. '
                             "'cancer_emphasis' keeps Normal at 1.0 and gives OSCC "
                             "--cancer_weight, useful after balanced sampling.")
    parser.add_argument('--cancer_weight', type=float, default=1.25,
                        help='OSCC loss weight used only with --class_weighting cancer_emphasis.')
    parser.add_argument('--train_sampler', type=str, default='shuffle',
                        choices=['shuffle', 'balanced', 'balanced_magnification', 'balanced_groups'],
                        help="'balanced' oversamples the minority class with replacement so each "
                             "training epoch sees roughly equal class counts. Augmentation remains "
                             "on-the-fly; no augmented files are written.")
    parser.add_argument('--appearance_profile', choices=['none', 'appearance_v2'], default='none',
                        help='Training-only appearance/scanner augmentation. Evaluation '
                             'uses the fixed profile selected by spatial_protocol.')
    parser.add_argument('--experiment_id', default='', choices=['', 'A', 'B', 'C', 'D', *SPATIAL_ARMS, *DETAIL_ARMS],
                        help='Named ablation, saved and checked with checkpoint provenance.')
    parser.add_argument('--spatial_protocol', default='source_v1', choices=['source_v1', 'shared512_v1'],
                        help='Separate spatial experiment: common 512px-long-side acquisition '
                             'simulation before arm-specific resize. Default preserves A-D.')
    parser.add_argument('--detail_protocol', default='none', choices=['none','whole_patch_v1'],
                        help='Separate Rahman-only global/detail experiment; requires its fixed configuration.')
    parser.add_argument('--aug', type=str, default='light',
                        choices=['light', 'medium', 'heavy'],
                        help="'light' applies only flips/90-degree rotations plus the selected "
                             "quality simulation. 'medium' and 'heavy' are retained as ablations.")
    parser.add_argument('--scale_aug', type=str, default='none',
                        choices=['none', 'mild', 'magnification'],
                        help="'magnification' is a legacy apparent-scale jitter, not physical "
                             "magnification matching. 'mild' keeps only "
                             "small scale jitter; 'none' disables scale augmentation.")
    parser.add_argument('--crop_strategy', type=str, default='resize',
                        choices=['resize', 'tissue', 'random', 'letterbox'],
                        help="'resize' compresses the whole field to image_size x image_size, "
                             "matching the low-quality scanner-output aim. 'tissue' uses a "
                             "simple saturation/brightness mask so random "
                             "training and multiscale eval crops are biased toward tissue. "
                             "'random' reproduces plain RandomCrop.")
    parser.add_argument('--quality_aug', type=str, default='low_quality',
                        choices=['none', 'low_quality'],
                        help="'low_quality' adds scanner-like blur/noise/JPEG/brightness and "
                             "mild stain-color variation during training only (legacy quality mode).")
    parser.add_argument('--quality_aug_prob', type=float, default=1.0,
                        help='Multiplier for low-quality augmentation probabilities when '
                             '--quality_aug low_quality in legacy quality mode.')
    parser.add_argument('--quality_mode', choices=['legacy', 'paired'], default='legacy',
                        help="'paired' trains on clean and simulated low-quality views and "
                             "validates/tests each quality separately. 'legacy' keeps the old transforms.")
    parser.add_argument('--quality_eval_seed', type=int, default=2026,
                        help='Fixed per-image corruption seed, shared across training seeds.')
    parser.add_argument('--eval_aug', type=str, default='center',
                        choices=['center', 'multiscale'],
                        help="'center' is deterministic and uses the configured spatial policy. "
                             "'multiscale' uses stochastic scale/crop sampling for TTA in "
                             "evaluate.py. train.py always validates deterministically.")
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--amp', action='store_true',
                        help='bfloat16 autocast (Ampere+). Skipped automatically if unsupported.')

    # ------------------------------------------- model selection / stopping
    parser.add_argument('--monitor', type=str, default='auc',
                        choices=['auc', 'balanced_acc', 'loss'],
                        help='Validation metric used to pick the best checkpoint. AUC is '
                             'threshold-free, so it does not interact with the class-weighted '
                             'decision boundary.')
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--patience_start_frac', type=float, default=0.3,
                        help='Do not count patience before this fraction of the training run.')

    parser.add_argument('--no_early_stopping', action='store_true',
                        help='Run the full epoch budget for controlled ablations; still save '
                             'the checkpoint with the best validation score.')

    # -------------------------------------------------------------- outputs
    parser.add_argument('--checkpoint_path', type=str, default='best_model.pth')
    parser.add_argument('--operating_point_path', type=str, default='operating_point.json',
                        help='Optional validation-fitted sensitivity-target operating point.')
    parser.add_argument('--skip_operating_point', action='store_true',
                        help='Skip validation-threshold fitting during training. Use with '
                             '--threshold_mode default_only at evaluation time.')
    parser.add_argument('--history_path', type=str, default='training_history.csv')
    parser.add_argument('--out_dir', type=str, default='results',
                        help='Directory for figures and metric exports.')

    # ---------------------------------------------------- evaluation extras
    parser.add_argument('--robustness', action='store_true',
                        help='Also evaluate under simulated acquisition/transmission degradation.')
    parser.add_argument('--n_bootstraps', type=int, default=2000)
    parser.add_argument('--n_eval_crops', type=int, default=1,
                        help='Number of stochastic eval crops to average. Use 1 with '
                             '--eval_aug center for a fast deterministic check.')
    parser.add_argument('--threshold_mode', type=str, default='default_only',
                        choices=['validation', 'default_only'],
                        help="Primary metrics always use threshold 0.50. 'default_only' "
                             "needs no operating-point file. 'validation' additionally "
                             "reports the frozen validation sensitivity-target threshold.")
    parser.add_argument('--skip_explanations', action='store_true',
                        help='Skip Grad-CAM++ / Integrated Gradients figures during evaluation.')
    parser.add_argument('--skip_tsne', action='store_true',
                        help='Skip t-SNE figures during evaluation.')
    parser.add_argument('--skip_probability_diagnostics', action='store_true',
                        help='Skip predicted-probability distribution summaries and plots.')

    # ------------------------------------------------------- reproducibility
    parser.add_argument('--seed', type=int, default=64)
    parser.add_argument('--cv_dataset', choices=['', 'alexandria', 'orchid', 'rahman'], default='')
    parser.add_argument('--cv_fold', type=int, default=0)
    parser.add_argument('--cv_arm', choices=['', 'reference', 'mixed'], default='')

    config = parser.parse_args(argv)
    from cv_protocol import active as cv_active, errors as cv_errors
    if cv_active(config):
        problems = cv_errors(config)
        if problems:
            parser.error('Shared CV protocol: ' + '; '.join(problems))
        config.external_test_paths = []
    elif config.cv_fold or config.cv_arm or config.train_sampler == 'balanced_groups':
        parser.error('CV options require --cv_dataset and the shared CV configuration.')
    if is_detail(config) or config.experiment_id in DETAIL_ARMS:
        errors = detail_errors(config)
        if errors:
            parser.error('Detail experiment: ' + '; '.join(errors))

    if not 0 <= config.label_smoothing < 1:
        parser.error('--label_smoothing must be in [0, 1).')
    if (config.appearance_profile != 'none' or config.train_sampler == 'balanced_magnification') \
            and config.quality_mode != 'paired':
        parser.error('Appearance and magnification ablations require --quality_mode paired.')
    if is_spatial(config) or config.experiment_id in SPATIAL_ARMS:
        errors = spatial_errors(config)
        if errors:
            parser.error('Spatial experiment: ' + '; '.join(errors))
    elif config.crop_strategy == 'letterbox':
        parser.error('Letterbox is reserved for the shared512_v1 spatial experiment.')
    if config.experiment_id in ('A', 'B', 'C', 'D'):
        expected = {
            'A': ('none', 'balanced', 0.0),
            'B': ('appearance_v2', 'balanced', 0.0),
            'C': ('appearance_v2', 'balanced_magnification', 0.0),
            'D': ('appearance_v2', 'balanced_magnification', 0.05),
        }[config.experiment_id]
        actual = (config.appearance_profile, config.train_sampler, config.label_smoothing)
        if actual != expected or config.quality_mode != 'paired' or config.class_weighting != 'none' or config.loss != 'ce':
            parser.error(f'Experiment {config.experiment_id} requires paired mode, CE, no class loss weighting '
                         f'and (appearance, sampler, smoothing)={expected}. Use ablation_common.sh.')

    if config.cache_size < config.image_size:
        parser.error(f'--cache_size ({config.cache_size}) must be >= --image_size '
                     f'({config.image_size}); the cache leaves no room to crop otherwise.')
    if config.val_frac + config.test_frac >= 1.0:
        parser.error('--val_frac + --test_frac must be < 1.0')
    if config.quality_mode == 'paired':
        allowed_crop = ('resize', 'letterbox') if is_spatial(config) else ('resize',)
        if (config.aug != 'light' or config.crop_strategy not in allowed_crop
                or config.eval_aug != 'center' or config.scale_aug != 'none'):
            parser.error(f'Paired quality requires --aug light --crop_strategy {"/".join(allowed_crop)} '
                         '--eval_aug center --scale_aug none.')
        if config.cache_root or config.external_cache_root:
            parser.error('Paired quality reads source images: use --cache_root= --external_cache_root=.')
        if not config.skip_operating_point or config.threshold_mode != 'default_only':
            parser.error('Paired quality uses threshold 0.50: pass --skip_operating_point '
                         '--threshold_mode default_only.')

    return config
