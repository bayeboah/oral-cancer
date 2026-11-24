"""
Shared metric definitions, so train.py and evaluate.py cannot drift apart.

Two conventions worth stating in the manuscript:

* Point estimates are the plug-in values computed on the actual sample. The
  bootstrap is used ONLY for the interval. Reporting the bootstrap *mean* as the
  point estimate (as the previous evaluate.py did) is a slightly different and
  mildly biased quantity.

* The bootstrap is STRATIFIED by class. An unstratified bootstrap on a 3:1
  imbalanced set of ~120 images occasionally draws a single-class resample; the
  previous code silently discarded those, which quietly shrank the effective
  number of replicates and skewed the interval.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss, fbeta_score


def safe_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(roc_auc_score(y_true, y_prob))


def safe_ap(y_true, y_prob):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(average_precision_score(y_true, y_prob))


def binary_metrics(y_true, y_prob, threshold=0.5):
    """All rates are defined with the positive class as 1 (OSCC)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    def _div(a, b):
        return float(a) / float(b) if b else float('nan')

    sens = _div(tp, tp + fn)
    spec = _div(tn, tn + fp)
    ppv = _div(tp, tp + fp)
    npv = _div(tn, tn + fn)
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
    confidence = np.where(y_pred == 1, y_prob, 1 - y_prob)
    correct = y_pred == y_true
    # Fixed equal-width confidence bins. Descriptive calibration diagnostics,
    # not a fitted calibrator and not used to choose a test threshold.
    ece = 0.0
    for i in range(15):
        selected = (confidence >= i / 15) & (confidence < (i + 1) / 15 if i < 14 else confidence <= 1)
        if np.any(selected):
            ece += float(np.mean(selected) * abs(np.mean(correct[selected]) - np.mean(confidence[selected])))

    return {
        'threshold': float(threshold),
        'accuracy': _div(tp + tn, len(y_true)),
        # Balanced accuracy is the number to lead with on an imbalanced set:
        # plain accuracy here has an 81.6% floor from the majority class alone.
        'balanced_accuracy': float(np.nanmean([sens, spec])),
        'sensitivity': sens,
        'specificity': spec,
        'ppv': ppv,
        'npv': npv,
        'f1': _div(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'f2': float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        'mcc': float((tp * tn - fp * fn) / denom) if denom else float('nan'),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'nll': float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped))),
        'ece15': ece,
        'confident_error_rate': float(np.mean((confidence >= .99) & ~correct)),
        'auc': safe_auc(y_true, y_prob),
        'auprc': safe_ap(y_true, y_prob),
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'n': int(len(y_true)),
        'n_pos': int(np.sum(y_true == 1)),
        'n_neg': int(np.sum(y_true == 0)),
    }


def threshold_at_sensitivity(y_true, y_prob, target_sensitivity=0.95):
    """Highest threshold still achieving `target_sensitivity` -- the operating
    point a screening/triage application actually cares about."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    ok = np.where(tpr >= target_sensitivity)[0]
    if len(ok) == 0:
        return 0.0
    t = float(thr[ok[np.argmin(fpr[ok])]])
    return float(np.clip(t, 0.0, 1.0)) if np.isfinite(t) else 0.5


def bootstrap_ci(y_true, y_prob, stat_fn, n_boot=2000, seed=42, alpha=0.05, groups=None):
    """Percentile CI from a class-stratified bootstrap.

    `groups`: cluster id per sample. When supplied, whole CLUSTERS are resampled
    instead of individual images. Acquisition blocks are a proxy for dependence,
    not verified patient identities. Pass groups=None for per-image intervals.
    Returns (lo, hi, n_effective_replicates).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    classes = np.unique(y_true)
    if len(classes) < 2 or len(y_true) < 4:
        return float('nan'), float('nan'), 0

    # units[c] = list of index-arrays; one array per resampling unit in class c
    units = []
    for c in classes:
        idx = np.where(y_true == c)[0]
        if groups is None:
            units.append([np.array([i]) for i in idx])
        else:
            g = np.asarray(groups)
            buckets = {}
            for i in idx:
                buckets.setdefault(g[i], []).append(i)
            units.append([np.asarray(v) for v in buckets.values()])
    if any(len(u) < 2 for u in units):
        return float('nan'), float('nan'), 0

    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(n_boot):
        parts = []
        for u in units:
            for j in rng.randint(0, len(u), len(u)):
                parts.append(u[j])
        idx = np.concatenate(parts)
        val = stat_fn(y_true[idx], y_prob[idx])
        if val is not None and np.isfinite(val):
            scores.append(val)
    if len(scores) < 20:
        return float('nan'), float('nan'), len(scores)
    scores = np.sort(np.asarray(scores))
    return (float(np.percentile(scores, 100 * alpha / 2)),
            float(np.percentile(scores, 100 * (1 - alpha / 2))),
            len(scores))


def stratified_bootstrap_ci(y_true, y_prob, stat_fn, n_boot=2000, seed=42, alpha=0.05):
    """Backwards-compatible naive (per-image) bootstrap."""
    return bootstrap_ci(y_true, y_prob, stat_fn, n_boot, seed, alpha, groups=None)


def n_independent_units(y_true, groups):
    """How many independent units actually back each class -- the number that
    determines how much the estimates can be trusted, not len(y_true)."""
    y_true = np.asarray(y_true).astype(int)
    if groups is None:
        return {int(c): int(np.sum(y_true == c)) for c in np.unique(y_true)}
    g = np.asarray(groups)
    return {int(c): len(set(g[y_true == c])) for c in np.unique(y_true)}


def _bootstrap_metrics(y_true, y_prob, threshold, n_boot, seed, groups):
    """Calculate all interval statistics on each shared draw just once."""
    y, p = np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
    keys = ('auc', 'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity', 'f2', 'brier')
    empty = {k: (float('nan'), float('nan'), 0) for k in keys}
    if len(np.unique(y)) < 2 or len(y) < 4:
        return empty
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    if len(g) != len(y):
        raise ValueError('Group count must match observations.')
    buckets = {}
    for i, group in enumerate(g):
        buckets.setdefault(group, []).append(i)
    if any(len(np.unique(y[idx])) != 1 for idx in buckets.values()):
        raise ValueError('Mixed-label bootstrap group; resolve data identities first.')
    units = [[np.asarray(idx) for idx in buckets.values() if y[idx[0]] == cls]
             for cls in np.unique(y)]
    if any(len(u) < 2 for u in units):
        return empty
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(n_boot):
        idx = np.concatenate([u[j] for u in units for j in rng.randint(0, len(u), len(u))])
        t, prob = y[idx], p[idx]
        pred = prob >= threshold
        tp, tn = np.sum(pred & (t == 1)), np.sum(~pred & (t == 0))
        fp, fn = np.sum(pred & (t == 0)), np.sum(~pred & (t == 1))
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        scores.append((safe_auc(t, prob), (tp + tn) / len(t), (sens + spec) / 2,
                       sens, spec, 5 * tp / (5 * tp + 4 * fn + fp), np.mean((t - prob) ** 2)))
    scores = np.asarray(scores)
    out = {}
    for i, key in enumerate(keys):
        finite = scores[:, i][np.isfinite(scores[:, i])] if scores.size else np.array([])
        lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) >= 20 else (np.nan, np.nan)
        out[key] = (float(lo), float(hi), len(finite))
    return out


def summarise(y_true, y_prob, threshold, n_boot=2000, seed=42, groups=None):
    """Point estimates plus 95% CIs.

    When `groups` is given the primary interval is a CLUSTER bootstrap and the
    naive per-image interval is also stored (suffix `_ci_low_naive`) so the
    difference between the two is visible rather than hidden.
    """
    out = binary_metrics(y_true, y_prob, threshold)
    stats = _bootstrap_metrics(y_true, y_prob, threshold, n_boot, seed, groups)
    naive = (_bootstrap_metrics(y_true, y_prob, threshold, n_boot, seed, None)
             if groups is not None else {})
    for name, (lo, hi, n_eff) in stats.items():
        out[f'{name}_ci_low'] = lo
        out[f'{name}_ci_high'] = hi
        out[f'{name}_ci_n'] = n_eff
        if groups is not None:
            nlo, nhi, _ = naive[name]
            out[f'{name}_ci_low_naive'] = nlo
            out[f'{name}_ci_high_naive'] = nhi

    units = n_independent_units(y_true, groups)
    out['n_units_neg'] = units.get(0, 0)
    out['n_units_pos'] = units.get(1, 0)
    out['clustered_ci'] = groups is not None
    return out


def format_row(name, m, key):
    lo, hi = m.get(f'{key}_ci_low'), m.get(f'{key}_ci_high')
    if lo is None or not np.isfinite(lo):
        return f'{name:<22}{m[key]:.4f}'
    tag = 'cluster' if m.get('clustered_ci') else 'naive'
    line = f'{name:<22}{m[key]:.4f}  (95% CI {lo:.4f}-{hi:.4f}, {tag})'
    nlo, nhi = m.get(f'{key}_ci_low_naive'), m.get(f'{key}_ci_high_naive')
    if nlo is not None and np.isfinite(nlo) and (hi - lo) > 0:
        line += f'   [naive would be {nlo:.4f}-{nhi:.4f}, {(hi-lo)/max(nhi-nlo,1e-9):.2f}x narrower]'
    return line


def paired_quality_difference(y_true, high_prob, low_prob, groups=None, n_boot=2000, seed=42):
    """Low-minus-high differences using the same resampled source units in both views."""
    y = np.asarray(y_true, dtype=int)
    high, low = np.asarray(high_prob), np.asarray(low_prob)
    if y.shape != high.shape or y.shape != low.shape:
        raise ValueError('Paired labels/probabilities must have identical shapes.')
    keys = ('auc', 'balanced_accuracy', 'sensitivity', 'specificity', 'accuracy', 'f1')

    def values(t, p):
        z = p >= .5
        tp, tn = np.sum(z & (t == 1)), np.sum(~z & (t == 0))
        fp, fn = np.sum(z & (t == 0)), np.sum(~z & (t == 1))
        sens = tp / (tp + fn) if tp + fn else np.nan
        spec = tn / (tn + fp) if tn + fp else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        return np.array([safe_auc(t, p), (sens + spec) / 2, sens, spec, (tp + tn) / len(t), f1])

    point = values(y, low) - values(y, high)
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    if len(g) != len(y):
        raise ValueError('Group count must match paired observations.')
    for unit in np.unique(g):
        if len(np.unique(y[g == unit])) != 1:
            raise ValueError('Mixed-label bootstrap group; resolve data identities first.')
    units = [[np.flatnonzero(g == unit) for unit in np.unique(g[y == cls])] for cls in (0, 1)]
    samples = []
    if all(len(u) >= 2 for u in units):
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            idx = np.concatenate([u[j] for u in units for j in rng.integers(0, len(u), len(u))])
            samples.append(values(y[idx], low[idx]) - values(y[idx], high[idx]))
    samples = np.asarray(samples)
    out = {'method': 'class-stratified paired cluster bootstrap' if groups is not None
           else 'class-stratified paired image bootstrap', 'n_source_images': len(y), 'metrics': {}}
    for i, key in enumerate(keys):
        finite = samples[:, i][np.isfinite(samples[:, i])] if samples.size else np.array([])
        interval = np.quantile(finite, [.025, .975]) if len(finite) >= 20 else [None, None]
        out['metrics'][key] = {'difference': float(point[i]), 'ci_low': interval[0],
                               'ci_high': interval[1], 'n_bootstraps': len(finite)}
    return out
