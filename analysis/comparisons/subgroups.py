"""Compute magnification (Alexandria 100x vs 400x) and differentiation-grade
(ORCHID WDOSCC/MDOSCC/PDOSCC) subgroup summaries across all 9 quality-v2 arms.
"""
import json
from collections import Counter
from pathlib import Path
import sys

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parent.parent
sys.path.insert(0, str(BUILD / 'deps'))

import numpy as np

V2_ROOT = ROOT / 'results/quality'
ARMS = (
    ('proposed', 'context'),
    ('reference_only', 'extension/reference_only'),
    ('shufflenetv2_x0_5', 'extension/shufflenetv2_x0_5'),
    ('mobilenetv3_small', 'extension/mobilenetv3_small'),
    ('efficientnet_b0', 'extension/efficientnet_b0'),
    ('resnet18', 'extension/resnet18'),
    ('ablation_no_consistency', 'extension/ablation_no_consistency'),
    ('ablation_no_context', 'extension/ablation_no_context'),
    ('ablation_no_wavelet', 'extension/ablation_no_wavelet'),
)


def summarize_subgroups(base_dir):
    evals = sorted(base_dir.glob('f*/s*/assessment/evaluation.json'))
    assert len(evals) == 9, f'Expected 9, got {len(evals)} in {base_dir}'
    res = {}
    for cond in ('reference', 'low', 'colour', 'severe', 'low_light', 'blur'):
        keys = ['reference_r0'] if cond == 'reference' else [f'{cond}_r{r}' for r in range(3)]
        acc = {}
        for ep in evals:
            rec = json.loads(ep.read_text(encoding='utf-8'))['subgroup_metrics']
            for k in keys:
                for sg, metrics in rec[k].items():
                    for m, v in metrics.items():
                        acc.setdefault(sg, {}).setdefault(m, []).append(float(v))
        res[cond] = {sg: {m: float(np.mean(vs)) for m, vs in md.items()} for sg, md in acc.items()}
    return res


def main():
    out = {'alexandria': {}, 'orchid': {}}
    for arm_key, rel in ARMS:
        out['alexandria'][arm_key] = summarize_subgroups(V2_ROOT / rel / 'alexandria')
        out['orchid'][arm_key] = summarize_subgroups(V2_ROOT / rel / 'orchid')

    m_a = [json.loads((ROOT / f'training/cv_manifests_v1/alexandria/fold{f}.json').read_text(encoding='utf-8')) for f in (1, 2, 3)]
    mag_cls = Counter()
    for m in m_a:
        for p in m['test']:
            info = m['inventory'][p]
            mag_cls[(f"{info['magnification']}x", info['label'])] += 1
    out['alexandria_counts'] = {f'{k[0]}_{k[1]}': v for k, v in sorted(mag_cls.items())}

    m_o = [json.loads((ROOT / f'training/cv_manifests_v1/orchid/fold{f}.json').read_text(encoding='utf-8')) for f in (1, 2, 3)]
    grade_cnt = Counter()
    for m in m_o:
        for p in m['test']:
            g = Path(p).name.split('_')[0]
            grade_cnt[g] += 1
    out['orchid_counts'] = dict(sorted(grade_cnt.items()))

    (BUILD / 'q2_subgroup_summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('Counts Alexandria:', out['alexandria_counts'])
    print('Counts ORCHID:', out['orchid_counts'])
    print('\n=== ALEXANDRIA 100x vs 400x (Main Low) ===')
    for k, r in out['alexandria'].items():
        print(f"  {k:24s} | 100x Low AUC {r['low']['100x']['auc']:.4f} (Bal {r['low']['100x']['balanced_accuracy']*100:5.2f}%) | "
              f"400x Low AUC {r['low']['400x']['auc']:.4f} (Bal {r['low']['400x']['balanced_accuracy']*100:5.2f}%)")
    print('\n=== ORCHID WD/MD/PD Sensitivity (Main Low & Colour) ===')
    for k, o in out['orchid'].items():
        print(f"  {k:24s} | Low WD/MD/PD: {o['low']['wdoscc']['sensitivity']*100:5.2f}% / {o['low']['mdoscc']['sensitivity']*100:5.2f}% / {o['low']['pdoscc']['sensitivity']*100:5.2f}% | "
              f"Col WD/MD/PD: {o['colour']['wdoscc']['sensitivity']*100:5.2f}% / {o['colour']['mdoscc']['sensitivity']*100:5.2f}% / {o['colour']['pdoscc']['sensitivity']*100:5.2f}%")


if __name__ == '__main__':
    main()

