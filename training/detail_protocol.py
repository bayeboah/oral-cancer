"""Frozen Rahman-only whole-image/detail comparison; no image/model imports."""
DETAIL_ARMS = ('GLOBAL', 'DETAIL')
DETAIL_PROTOCOL = 'whole_patch_v1'
SOURCE_LIMIT = 2048
PATCH_WINDOW = 512
PATCH_STRIDE = 256
PATCH_COUNT = 4
TISSUE_MIN = 0.5
DATASET_SHA = 'c5c185e360252fe1cb0fb6feb0371df755c77733293a00f778bf098e12388051'
MANIFESTS = {
    1: '09123e0c2b8a41c3ea16405a58e565be13a8c0412098eab2b23cbbb3769b148c',
    2: '4aa458600cf866d4f796e572bc807697cc3aa477e86b99ce142eaaedfdef5e29',
    3: 'a954fe0952fd0c9577830384dd300c7c437ff708397f4663e8f9b62e8e1aa698',
}


def is_detail(config):
    return getattr(config, 'detail_protocol', 'none') == DETAIL_PROTOCOL


def detail_errors(config):
    required = dict(detail_protocol=DETAIL_PROTOCOL, spatial_protocol='source_v1',
                    image_size=256, crop_strategy='resize', quality_mode='paired',
                    appearance_profile='none', train_sampler='balanced', label_smoothing=0.0,
                    class_weighting='none', loss='ce', interpolation='area', aug='light',
                    scale_aug='none', eval_aug='center', quality_eval_seed=2026, n_eval_crops=1,
                    cache_root='', external_cache_root='', skip_operating_point=True,
                    threshold_mode='default_only', skip_explanations=True, skip_tsne=True,
                    embed_dim=128, batch_size=8, dropout=0.2, in_channels=3, num_classes=2,
                    num_epochs=150, no_early_stopping=True, optimizer='adamw', learning_rate=3e-4,
                    weight_decay=1e-4, scheduler='cosine', monitor='auc', group_split='block', block_size=5)
    errors = [f'{k} must be {v!r}' for k,v in required.items() if getattr(config,k,None) != v]
    if getattr(config,'experiment_id','') not in DETAIL_ARMS:
        errors.append('experiment_id must be GLOBAL or DETAIL')
    if getattr(config,'seed',0) not in MANIFESTS:
        errors.append('seed must be 1, 2 or 3')
    return errors


def verify_rahman(config, provenance):
    if (provenance.get('dataset_sha256') != DATASET_SHA
            or provenance.get('manifest_sha256') != MANIFESTS.get(config.seed)
            or provenance.get('class_names') != ['Normal','OSCC']):
        raise RuntimeError('Detail protocol requires the original verified Rahman inventory and seed manifest.')


def detail_spec(config):
    import hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parent
    implementations={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                     for name in ('detail_protocol.py','detail_inputs.py','model/detail.py','model/MBC.py')}
    return dict(protocol=DETAIL_PROTOCOL, arm=config.experiment_id, source_limit=SOURCE_LIMIT,
                source_resize='AREA_downscale_only', global_view='whole_field_AREA_256_square',
                patch_count=PATCH_COUNT if config.experiment_id=='DETAIL' else 0,
                patch_window=PATCH_WINDOW, patch_stride=PATCH_STRIDE, tissue_min=TISSUE_MIN,
                patch_selection='one_per_quadrant; random_train; center_nearest_eligible_eval; max_tissue_fallback',
                selection_mask='uncorrupted_source', corruption_stage='source_before_any_view',
                quality_profile='source_detail_v1', small_source_padding='bottom_right_white_to_512',
                normalization='mean0.5_std0.5', encoder='MultiStreamWaveletNet128',
                aggregation='global_plus_attention_patch_embeddings' if config.experiment_id=='DETAIL' else 'global_embedding',
                label_unit='source_image', batch_size=8, dropout=0.2,
                implementation_sha256=implementations)
