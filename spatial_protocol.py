"""Fixed definitions for the separate whole-field spatial experiment."""
SPATIAL_ARMS = {'R256': (256, 'resize'), 'P256': (256, 'letterbox'),
                'P384': (384, 'letterbox')}
SPATIAL_PROTOCOL = 'shared512_v1'
SOURCE_CANVAS = 512


def is_spatial(config):
    return getattr(config, 'spatial_protocol', 'source_v1') == SPATIAL_PROTOCOL


def quality_profile(config):
    from detail_protocol import is_detail
    if is_detail(config):
        return 'source_detail_v1'
    return 'spatial_shared512_v1' if is_spatial(config) else 'scanner_simulation_v1'


def spatial_errors(config):
    """Validate named arms without constraining train/eval-only options."""
    arm = getattr(config, 'experiment_id', '')
    if arm not in SPATIAL_ARMS:
        return ['shared512_v1 requires experiment_id R256, P256 or P384']
    size, crop = SPATIAL_ARMS[arm]
    required = dict(spatial_protocol=SPATIAL_PROTOCOL, image_size=size, crop_strategy=crop,
                    quality_mode='paired', appearance_profile='none', train_sampler='balanced',
                    label_smoothing=0.0, class_weighting='none', loss='ce',
                    interpolation='area', aug='light', scale_aug='none', eval_aug='center',
                    quality_eval_seed=2026, n_eval_crops=1, cache_root='', external_cache_root='',
                    skip_operating_point=True, threshold_mode='default_only')
    return [f'{key} must be {expected!r}' for key, expected in required.items()
            if getattr(config, key, None) != expected]
