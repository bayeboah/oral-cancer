"""Final-checkpoint Grad-CAM++ explainability and low-light failure inspection.

Generates publication-ready Fig. 3 directly from the frozen fold-1, seed-1
checkpoints in context_study_runs_v1 without altering any saved run records.
"""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from config import get_config
from cv_evaluate import corruption_seed, transform
from cv_protocol import arguments
from data_integrity import atomic_json, file_hash
from data_loader import load_or_create_splits, tissue_mask
from model.context_net import MultiStreamWaveletNetContext

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'context_study_runs_v1'
OUT_DIR = ROOT / 'q1_extension_runs_v1' / 'explainability'
FIG_DIR = ROOT / 'manuscript_mbec_20261123' / 'figures'


class GradCAMPP:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self.fh = target_layer.register_forward_hook(self._fwd)
        self.bh = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _inp, out):
        self.activations = out.detach()

    def _bwd(self, _m, _gin, gout):
        self.gradients = gout[0].detach()

    def remove(self):
        self.fh.remove()
        self.bh.remove()

    def __call__(self, x, class_idx=1):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        prob_oscc = float(torch.softmax(logits.detach().float(), dim=1)[0, 1].item())
        score = logits[0, class_idx]
        score.backward()
        grads = self.gradients
        acts = self.activations
        g2 = grads.pow(2)
        g3 = grads.pow(3)
        denom = 2.0 * g2 + (acts * g3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = g2 / (denom + 1e-8)
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        return cam, prob_oscc


def read_pred_map(csv_path):
    out = {}
    with csv_path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            out[row['file']] = (int(row['y_true']), float(row['y_prob']))
    return out


def select_cases(dataset, fold, seed):
    assess = RUNS / dataset / f'f{fold}' / f's{seed}' / 'assessment'
    ref = read_pred_map(assess / 'predictions_reference_r0.csv')
    low = read_pred_map(assess / 'predictions_low_r0.csv')
    ll = read_pred_map(assess / 'predictions_low_light_r0.csv')

    # 1. Clear OSCC TP (high prob across reference, low-quality, and low-light)
    tp = max(
        (f for f, (y, p) in ref.items() if y == 1 and p >= 0.85 and low[f][1] >= 0.75 and ll[f][1] >= 0.70),
        key=lambda f: ref[f][1] + low[f][1],
    )
    # 2. Clear Normal TN (low prob across reference, low-quality, and low-light)
    tn_cands = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.15 and low[f][1] <= 0.25 and ll[f][1] < 0.50]
    if not tn_cands:
        tn_cands = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.20 and low[f][1] <= 0.30]
    tn = min(tn_cands, key=lambda f: ref[f][1] + low[f][1] + 0.2 * ll[f][1])

    # 3. Characteristic low-light failure case:
    #    Rahman -> Normal flipped to OSCC (false positive)
    #    ORCHID -> OSCC flipped to Normal (false negative)
    if dataset == 'rahman':
        fp_flips = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.20 and low[f][1] <= 0.30 and ll[f][1] >= 0.80]
        fail = max(fp_flips, key=lambda f: ll[f][1] - ref[f][1])
        fail_role = 'Low-light FP (Normal \u2192 OSCC)'
    else:
        fn_flips = [f for f, (y, p) in ref.items() if y == 1 and p >= 0.85 and low[f][1] >= 0.75 and ll[f][1] <= 0.15]
        fail = max(fn_flips, key=lambda f: ref[f][1] - ll[f][1])
        fail_role = 'Low-light FN (OSCC \u2192 Normal)'

    return [
        ('OSCC True Positive', tp, 1),
        ('Normal True Negative', tn, 0),
        (fail_role, fail, ref[fail][0]),
    ]


def render_view(config, rel_path, condition):
    full = Path(config.train_data_path) / rel_path
    with Image.open(full) as im:
        rgb = np.array(im.convert('RGB'))
    tf = transform(config, condition)
    if condition != 'reference':
        tf.set_random_seed(corruption_seed(config, condition, 0))
    res = tf(image=rgb, mask=tissue_mask(rgb))
    tensor = res['image']  # normalized [-1, 1]
    vis = ((tensor.permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
    return tensor.unsqueeze(0), vis


def overlay_cam(rgb_uint8, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blend = (0.58 * rgb_uint8.astype(np.float32) + 0.42 * heat.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return blend


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42})

    audit = {'device': str(device), 'datasets': {}}
    rows_data = []

    # Outer fold 1 for both cohorts; seed 2 on ORCHID (epoch 42) avoids the early-stopped
    # epoch-2 outlier (f1/s1) and reflects ORCHID's cohort-wide low-light FN pattern.
    specs = [('rahman', 1, 1), ('orchid', 1, 2)]
    for dataset, fold, seed in specs:
        argv = arguments(dataset, fold, 'mixed', seed, str(ROOT / 'cv_manifests_v1'), str(RUNS), 0)
        config = get_config(argv)

        ckpt_path = RUNS / dataset / f'f{fold}' / f's{seed}' / 'best_model.pth'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model = MultiStreamWaveletNetContext(in_channels=3, embed_dim=128, num_classes=2, dropout=0.2).to(device)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        cam_engine = GradCAMPP(model, model.stream_fuse)

        cases = select_cases(dataset, fold, seed)
        ds_audit = {'fold': fold, 'seed': seed, 'epoch': ckpt['epoch'],
                    'checkpoint_sha256': file_hash(ckpt_path), 'cases': []}

        for role, rel_path, true_label in cases:
            case_imgs = {}
            case_probs = {}
            for cond in ('reference', 'low', 'low_light'):
                x, vis = render_view(config, rel_path, cond)
                cam, prob = cam_engine(x.to(device), class_idx=1)
                case_imgs[cond] = (vis, overlay_cam(vis, cam))
                case_probs[cond] = round(prob, 4)
            ds_audit['cases'].append({
                'role': role, 'file': rel_path, 'y_true': true_label,
                'p_oscc': case_probs,
            })
            rows_data.append((dataset, role, case_imgs, case_probs))

        cam_engine.remove()
        audit['datasets'][dataset] = ds_audit

    # Build 6-row x 4-col publication figure:
    # Col 0: Reference RGB | Col 1: Reference Grad-CAM++ | Col 2: Low-Quality Grad-CAM++ | Col 3: Low-Light Grad-CAM++
    fig, axes = plt.subplots(6, 4, figsize=(7.0, 9.6))
    col_titles = ['Reference image', 'Reference\nGrad-CAM++ (OSCC)', 'Main low-quality\nGrad-CAM++ (OSCC)', 'Low-light stress\nGrad-CAM++ (OSCC)']
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=8.5, fontweight='bold', pad=6)

    for r, (dataset, role, imgs, probs) in enumerate(rows_data):
        ds_label = 'Rahman' if dataset == 'rahman' else 'ORCHID'
        panels = [
            (imgs['reference'][0], ''),
            (imgs['reference'][1], f'P(OSCC)={probs["reference"]:.2f}'),
            (imgs['low'][1], f'P(OSCC)={probs["low"]:.2f}'),
            (imgs['low_light'][1], f'P(OSCC)={probs["low_light"]:.2f}'),
        ]
        for c, (img, label) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
                sp.set_color('#888888')
            if label:
                ax.text(0.5, -0.09, label, transform=ax.transAxes, ha='center', va='top', fontsize=7.5)
        axes[r, 0].set_ylabel(f'{ds_label}\n{role}', fontsize=7.5, fontweight='bold', rotation=90, labelpad=6)

    fig.tight_layout(h_pad=1.2, w_pad=0.35)
    for ext in ('png', 'pdf', 'eps'):
        fig.savefig(FIG_DIR / f'Fig3_gradcam_stress.{ext}', dpi=600, facecolor='white', bbox_inches='tight')
    plt.close(fig)

    atomic_json(OUT_DIR / 'explainability_audit.json', audit)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
