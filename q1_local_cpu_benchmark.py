"""Apples-to-apples local single-threaded CPU benchmark + exact MACs/parameters
across the proposed model, all 4 matched baselines, and architectural ablations
on the exact same Windows workstation CPU used for context_study_runs_v1.
"""
import io
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import numpy as np
import torch
import torch.nn as nn

from config import get_config
from cv_evaluate import transform
from cv_protocol import arguments
from data_integrity import atomic_json
from data_loader import PathImageDataset, load_or_create_splits
from model.context_net import MultiStreamWaveletNetContext
from q1_extension import build_model

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / 'q1_extension_runs_v1' / 'local_cpu_benchmark.json'


def count_macs(model, input_shape=(1, 3, 256, 256)):
    """Count multiply-accumulate operations (MACs) for standard Conv2d/Linear/F.conv2d."""
    macs = [0]
    hooks = []

    def conv_hook(m, inp, out):
        # out: [B, Cout, Hout, Wout]
        b, cout, hout, wout = out.shape
        cin_per_group = m.in_channels // m.groups
        kh, kw = m.kernel_size
        macs[0] += b * cout * hout * wout * cin_per_group * kh * kw

    def linear_hook(m, inp, out):
        elems = out.numel() // out.shape[-1]
        macs[0] += elems * m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    # Also account for fixed Haar DWT F.conv2d if UltraLightDWTStream is present
    for m in model.modules():
        if m.__class__.__name__ == 'UltraLightDWTStream':
            def dwt_hook(mod, inp, out):
                # 4*C output channels, 2x2 kernel, stride 2 -> H/2 x W/2
                x = inp[0]
                b, c, h, w = x.shape
                macs[0] += b * (4 * c) * (h // 2) * (w // 2) * 4
            hooks.append(m.register_forward_hook(dwt_hook))

    x = torch.randn(*input_shape)
    with torch.inference_mode():
        model.eval()(x)
    for h in hooks:
        h.remove()
    return int(macs[0])


def serialized_bytes(model, name):
    buf = io.BytesIO()
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': name,
        'class_names': ['Normal', 'OSCC'],
        'pos_idx': 1,
        'threshold': 0.5,
    }, buf)
    return buf.tell()


def main():
    torch.set_num_threads(1)
    datasets = {}
    for ds_name in ('rahman', 'orchid'):
        argv = arguments(ds_name, 1, 'mixed', 1, str(ROOT / 'cv_manifests_v1'), str(ROOT / 'context_study_runs_v1'), 0)
        cfg = get_config(argv)
        payload = json.loads((ROOT / 'cv_manifests_v1' / ds_name / 'fold1.json').read_text(encoding='utf-8'))
        paths = payload['val'][:20]
        labels = [int(payload['inventory'][p]['label'] == 'OSCC') for p in paths]
        datasets[ds_name] = PathImageDataset(cfg.train_data_path, paths, labels,
                                             transform(cfg, 'reference'))

    models_spec = [
        ('proposed_context_net', lambda: MultiStreamWaveletNetContext(3, 128, 2, 0.2)),
        ('shufflenetv2_x0_5', lambda: build_model('shufflenetv2_x0_5')),
        ('mobilenetv3_small', lambda: build_model('mobilenetv3_small')),
        ('efficientnet_b0', lambda: build_model('efficientnet_b0')),
        ('resnet18', lambda: build_model('resnet18')),
        ('ablation_no_context', lambda: build_model('ablation_no_context')),
        ('ablation_no_wavelet', lambda: build_model('ablation_no_wavelet')),
    ]

    results = {
        'device': platform.processor(),
        'platform': platform.platform(),
        'torch': torch.__version__,
        'threads': 1,
        'batch_size': 1,
        'precision': 'fp32',
        'warmup_repetitions': 10,
        'timed_repetitions': 100,
        'models': {},
    }

    for name, factory in models_spec:
        model = factory().eval().cpu()
        if name == 'proposed_context_net':
            ckpt = torch.load(ROOT / 'context_study_runs_v1' / 'rahman' / 'f1' / 's1' / 'best_model.pth',
                              map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'], strict=True)

        params = sum(p.numel() for p in model.parameters())
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in model.state_dict().values()}
        macs = count_macs(model)
        fbytes = serialized_bytes(model, name)

        timings = {}
        for ds_name, ds in datasets.items():
            example = ds[0][0].unsqueeze(0)
            fwd, pipe = [], []
            with torch.inference_mode():
                for _ in range(10):
                    model(example)
                for i in range(100):
                    t0 = time.perf_counter()
                    model(example)
                    fwd.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    model(ds[i % len(ds)][0].unsqueeze(0))
                    pipe.append((time.perf_counter() - t0) * 1000.0)
            timings[ds_name] = {
                'forward_ms': {'median': round(float(np.median(fwd)), 2), 'p95': round(float(np.percentile(fwd, 95)), 2)},
                'decode_preprocess_forward_ms': {'median': round(float(np.median(pipe)), 2), 'p95': round(float(np.percentile(pipe, 95)), 2)},
            }

        results['models'][name] = {
            'parameters': params,
            'state_tensor_bytes': sum(storages.values()),
            'serialized_bytes': fbytes,
            'serialized_mb': round(fbytes / 1e6, 2),
            'macs': macs,
            'mmacs': round(macs / 1e6, 2),
            'timings': timings,
        }
        print(f'{name:24s} | params={params:>10,} | {fbytes/1e6:5.2f} MB | {macs/1e6:7.1f} MMACs | '
              f'Rahman fwd={timings["rahman"]["forward_ms"]["median"]:6.1f} ms, e2e={timings["rahman"]["decode_preprocess_forward_ms"]["median"]:6.1f} ms | '
              f'ORCHID e2e={timings["orchid"]["decode_preprocess_forward_ms"]["median"]:6.1f} ms', flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT_PATH, results)
    print(f'\nSaved -> {OUT_PATH}', flush=True)


if __name__ == '__main__':
    main()
