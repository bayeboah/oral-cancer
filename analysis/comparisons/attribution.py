"""Recreate supplementary maps from the two archived fold 1 seed 1 checkpoints."""

import csv
import json
import os
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parent.parent
sys.path.insert(0, str(ROOT / 'training'))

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
from data_loader import seed_operations, tissue_mask
from model.context_net import MultiStreamWaveletNetContext

V2_RUNS = ROOT / 'results/quality' / 'context'
FIG_DIR = BUILD
OUT_JSON = BUILD / 'attribution_replay.json'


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
    assess = V2_RUNS / dataset / f'f{fold}' / f's{seed}' / 'assessment'
    ref = read_pred_map(assess / 'predictions_reference_r0.csv')
    low = read_pred_map(assess / 'predictions_low_r0.csv')
    ll = read_pred_map(assess / 'predictions_low_light_r0.csv')

    # 1. Clear OSCC TP (high prob across reference and low-quality)
    tp_cands = [f for f, (y, p) in ref.items() if y == 1 and p >= 0.85 and low[f][1] >= 0.80 and ll[f][1] >= 0.70]
    if not tp_cands:
        tp_cands = [f for f, (y, p) in ref.items() if y == 1 and p >= 0.85 and low[f][1] >= 0.75]
    tp = max(tp_cands, key=lambda f: ref[f][1] + low[f][1])

    # 2. Clear Normal TN (low prob across reference and low-quality)
    tn_cands = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.15 and low[f][1] <= 0.25 and ll[f][1] < 0.50]
    if not tn_cands:
        tn_cands = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.20 and low[f][1] <= 0.30]
    tn = min(tn_cands, key=lambda f: ref[f][1] + low[f][1] + 0.2 * ll[f][1])

    # 3. Dominant low-light failure mode on this cohort (FP vs FN)
    fp_flips = [f for f, (y, p) in ref.items() if y == 0 and p <= 0.20 and low[f][1] <= 0.30 and ll[f][1] >= 0.75]
    fn_flips = [f for f, (y, p) in ref.items() if y == 1 and p >= 0.80 and low[f][1] >= 0.70 and ll[f][1] <= 0.25]
    if len(fn_flips) >= len(fp_flips) and fn_flips:
        fail = max(fn_flips, key=lambda f: ref[f][1] - ll[f][1])
        fail_role = 'Low-light FN (OSCC \u2192 Normal)'
    elif fp_flips:
        fail = max(fp_flips, key=lambda f: ll[f][1] - ref[f][1])
        fail_role = 'Low-light FP (Normal \u2192 OSCC)'
    else:
        # Fallback: largest probability shift under low_light
        fail = max(ref, key=lambda f: abs(ref[f][1] - ll[f][1]))
        fail_role = 'Low-light shift'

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
    base_seed = corruption_seed(config, condition, 0)
    namespace = getattr(tf, 'quality_namespace', None)
    if namespace:
        seed_operations(tf, 'eval', *namespace, base_seed, str(rel_path))
    else:
        import hashlib
        key = f'{base_seed}:{rel_path}'
        per_file_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')
        tf.set_random_seed(per_file_seed)
    res = tf(image=rgb, mask=tissue_mask(rgb))
    tensor = res['image']
    vis = ((tensor.permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
    return tensor.unsqueeze(0), vis


def overlay_cam(rgb_uint8, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (0.58 * rgb_uint8.astype(np.float32) + 0.42 * heat.astype(np.float32)).clip(0, 255).astype(np.uint8)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42})

    audit = {'device': str(device), 'protocol': 'quality_v2', 'datasets': {}}
    rows_data = []

    for dataset, fold, seed in [('alexandria', 1, 1), ('orchid', 1, 1)]:
        argv = arguments(dataset, fold, 'mixed', seed, str(ROOT / 'training/cv_manifests_v1'), str(V2_RUNS), 0)
        config = get_config(argv)
        config.train_data_path = str(ROOT / 'data' / ('alexandria' if dataset=='alexandria' else 'processed_train'))
        ckpt_path = V2_RUNS / dataset / f'f{fold}' / f's{seed}' / 'best_model.pth'
        assert file_hash(ckpt_path)==json.loads((BUILD/'q2_explainability_audit.json').read_bytes())['datasets'][dataset]['checkpoint_sha256']
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model = MultiStreamWaveletNetContext(in_channels=3, embed_dim=128, num_classes=2, dropout=0.2).to(device)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        cam_engine = GradCAMPP(model, model.stream_fuse)

        cases = select_cases(dataset, fold, seed)
        ds_audit = {
            'fold': fold, 'seed': seed, 'epoch': ckpt['epoch'],
            'checkpoint_sha256': file_hash(ckpt_path), 'cases': [],
        }

        for role, rel_path, true_label in cases:
            case_imgs, case_probs = {}, {}
            for cond in ('reference', 'low', 'low_light'):
                x, vis = render_view(config, rel_path, cond)
                cam, prob = cam_engine(x.to(device), class_idx=1)
                case_imgs[cond] = (vis, overlay_cam(vis, cam))
                case_probs[cond] = round(prob, 4)
            ds_audit['cases'].append({
                'role': role, 'file': rel_path, 'y_true': true_label, 'p_oscc': case_probs,
            })
            rows_data.append((dataset, role, case_imgs, case_probs))

        cam_engine.remove()
        audit['datasets'][dataset] = ds_audit

    for j,n in enumerate(['alexandria','orchid']):
        fig,axes=plt.subplots(3,4,figsize=(7.25,5.65))
        for ax,title in zip(axes[0],['Reference field','Reference map','Main map','Low-light map']):
            ax.set_title(title,size=10,color='#193c52',weight='bold')
        for row,(_,role,images,probs) in enumerate(rows_data[3*j:3*j+3]):
            for c,key in enumerate(['reference','reference','low','low_light']):
                ax=axes[row,c];ax.imshow(images[key][int(c>0)]);ax.set_xticks([]);ax.set_yticks([])
                for sp in ax.spines.values():sp.set_visible(False)
                if c:ax.set_xlabel('P(OSCC) = %.4f'%probs[key],fontsize=8.5,labelpad=3)
                else:ax.set_ylabel(['True positive','True negative','Low-light miss'][row],weight='bold',color='#193c52')
        fig.tight_layout(pad=0.5,h_pad=1,w_pad=.55)
        fig.savefig(ROOT/'figures'/f'FigS{j+1}.png',dpi=400,bbox_inches='tight')
        plt.close(fig)
    atomic_json(OUT_JSON,audit)
    for name,info in audit['datasets'].items():
        for case in info['cases']:
            for k,p in case['p_oscc'].items():
                q=read_pred_map(V2_RUNS/name/'f1/s1/assessment'/f'predictions_{k}_r0.csv')[case['file']][1]
                archived=json.loads((BUILD/'q2_explainability_audit.json').read_bytes())['datasets'][name]['cases']
                assert abs(p-next(x['p_oscc'][k] for x in archived if x['file']==case['file'])) < 0.001
                assert (p>=.5)==(q>=.5)
                print(name,k,'displayed vs saved absolute difference',abs(p-q))
    print('maps verified')
main()

