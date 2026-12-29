"""Summarize the nine fitted instances per dataset, strategy and condition."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
fits = pd.read_csv(root / 'analysis/robustness/fits.csv')
keys = ['dataset', 'arm', 'condition']
assert not fits.duplicated(keys + ['fold', 'seed']).any()
assert len(fits) == 1620 and fits.groupby(keys).size().eq(9).all()
scores = ['auc', 'sensitivity', 'specificity', 'balanced_accuracy', 'brier']
summary = fits.groupby(keys, as_index=False)[scores].mean()
ece = pd.read_csv(root / 'analysis/diagnostics/ece.csv').query("type == 'confidence'")
summary = summary.merge(ece[keys + ['error']], on=keys, validate='1:1', how='left')
summary = summary.rename(columns={'error': 'confidence_ece'})
summary['arm'] = summary.arm.replace({'proposed': 'paired_js', 'ablation_no_consistency': 'paired'})
summary['condition'] = summary.condition.replace({'low': 'main'})
summary.to_csv(root / 'results/performance.csv', index=False, float_format='%.8f')
light = fits.query("condition == 'low_light' and arm in ['reference_only','proposed','ablation_no_consistency']").copy()
light['all_normal'] = (light.sensitivity == 0) & (light.specificity == 1)
light['all_oscc'] = (light.sensitivity == 1) & (light.specificity == 0)
light['arm'] = light.arm.replace({'proposed': 'paired_js', 'ablation_no_consistency': 'paired'})
light.groupby(keys[:2]).agg(fits=('seed','size'),median_sensitivity=('sensitivity','median'),
    all_normal=('all_normal','sum'),all_oscc=('all_oscc','sum')).to_csv(
    root / 'results/low_light_failures.csv', float_format='%.8f')
assert summary.confidence_ece.notna().sum() == 60
print('Verified 180 performance rows including 60 confidence ECE values.')
