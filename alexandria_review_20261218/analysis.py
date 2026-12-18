from pathlib import Path
import csv, hashlib, json, sys
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
NBOOT = 5000
HASHES = {}

def read_json(path):
    data = path.read_bytes()
    HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)

def group_draws(y, groups, rng):
    # Same ordering and algorithm as cv_report.group_draws.
    unique, inverse = np.unique(groups, return_inverse=True)
    strata = defaultdict(list)
    for index in range(len(unique)):
        strata[tuple(sorted(set(y[inverse == index])))].append(index)
    counts = np.zeros((NBOOT, len(unique)), dtype=np.int32)
    for members in strata.values():
        counts[:, members] = rng.multinomial(len(members), np.ones(len(members)) / len(members), NBOOT)
    return counts.astype(float), inverse

def auc_draws(y, p, counts, inv):
    """Exact tie-aware weighted AUC using group concordance matrices."""
    ng = counts.shape[1]
    order = np.argsort(p, kind='stable')
    yy, pp, gg = y[order], p[order], inv[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(pp))]
    ends = np.r_[starts[1:], len(pp)]
    lengths = ends - starts
    neg = np.zeros((len(y), ng))
    neg[np.flatnonzero(yy == 0), gg[yy == 0]] = 1
    cumulative = np.vstack((np.zeros((1, ng)), np.cumsum(neg, axis=0)))
    contribution = np.repeat((cumulative[starts] + cumulative[ends]) / 2, lengths, axis=0)
    concordance = np.zeros((ng, ng))
    np.add.at(concordance, gg[yy == 1], contribution[yy == 1])
    pos_count = np.bincount(inv[y == 1], minlength=ng)
    neg_count = np.bincount(inv[y == 0], minlength=ng)
    result = ((counts @ concordance) * counts).sum(axis=1) / ((counts @ pos_count) * (counts @ neg_count))
    # Independent implementation verifies ordinary and resampled AUCs.
    point = concordance.sum() / (pos_count.sum() * neg_count.sum())
    assert abs(point - roc_auc_score(y, p)) < 1e-12
    for j in (0, 1, 17):
        assert abs(result[j] - roc_auc_score(y, p, sample_weight=counts[j, inv])) < 1e-12
    return point, result

def load_prediction(base, fold, seed, condition, realization, paths, y, groups):
    folder = base / f'f{fold}' / f's{seed}' / 'assessment'
    record = read_json(folder / 'evaluation.json')
    assert record['complete']
    entry = record['entries'][f'{condition}_r{realization}']
    path = folder / entry['file']
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == entry['sha256']
    HASHES[str(path.relative_to(ROOT))] = digest
    rows = list(csv.DictReader(data.decode('utf-8').splitlines()))
    assert [r['file'] for r in rows] == paths
    assert np.array_equal([int(r['y_true']) for r in rows], y)
    assert [r['group'] for r in rows] == groups
    p = np.array([float(r['y_prob']) for r in rows])
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    return p

def interval(point, draws):
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(estimate=float(point), low=float(lo), high=float(hi))

def validation_threshold(base, fold, seed, manifest):
    folder = base / f'f{fold}' / f's{seed}'
    record = read_json(folder / 'completed.json')
    path = folder / 'validation_low.csv'
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == record['artifacts']['validation_low.csv']
    HASHES[str(path.relative_to(ROOT))] = digest
    rows = list(csv.DictReader(data.decode('utf-8').splitlines()))
    paths = [r['file'] for r in rows]
    assert len(set(paths)) == len(paths) and set(paths) == set(manifest['val'])
    assert not set(paths).intersection(manifest['test'])
    y = np.array([int(r['y_true']) for r in rows])
    assert np.array_equal(y, [int(manifest['inventory'][p]['label'] == 'OSCC') for p in paths])
    assert [r['group'] for r in rows] == [manifest['group_ids'][p] for p in paths]
    p = np.array([float(r['y_prob']) for r in rows])
    positives = np.sort(p[y == 1])
    threshold = float(positives[len(positives)-int(np.ceil(.95*len(positives)))])
    sensitivity = float(np.mean(positives >= threshold))
    assert sensitivity >= .95
    return threshold, sensitivity

def operating_metrics(y, p, threshold, counts, inv):
    pred = p >= threshold
    ng = counts.shape[1]
    npos = np.bincount(inv[y == 1], minlength=ng)
    nneg = np.bincount(inv[y == 0], minlength=ng)
    tp = np.bincount(inv[(y == 1) & pred], minlength=ng)
    tn = np.bincount(inv[(y == 0) & ~pred], minlength=ng)
    point = np.array([tp.sum()/npos.sum(), tn.sum()/nneg.sum()])
    draws = np.column_stack(((counts@tp)/(counts@npos), (counts@tn)/(counts@nneg)))
    return point, draws

out=Path(__file__).parent
threadpool_limits(1)
rng=np.random.default_rng(2026)
runs=[];thresholds=[];est={};intervals=[]
def add(name,c,metric,x):
 intervals.append(dict(model=name,condition=c,metric=metric,**interval(x[0],x[1:])))
for fold in range(1,4):
 m=read_json(ROOT/f'cv_manifests_v1/alexandria/fold{fold}.json')
 paths=m['test'];groups=[m['group_ids'][x] for x in paths]
 y=np.array([int(m['inventory'][x]['label']=='OSCC') for x in paths])
 mag=np.array([m['inventory'][x]['magnification'] for x in paths])
 counts,inv=group_draws(y,groups,rng)
 for f in sorted((ROOT/'results_alexandria_v1').rglob('statistics.json')):
  base=f.parents[1];name='proposed' if base.parent.name=='context' else base.parent.name
  saved=read_json(f)
  if fold==1:est[name]=defaultdict(lambda:np.zeros(NBOOT+1))
  for seed in range(1,4):
   th,vs=validation_threshold(base,fold,seed,m)
   thresholds.append([name,fold,seed,th,vs])
   for c in saved['metrics']:
    nr=1 if c=='reference' else 3
    for r in range(nr):
     p=load_prediction(base,fold,seed,c,r,paths,y,groups)
     if c in ('reference','low','blur','low_light','severe'):
      v,b=auc_draws(y,p,counts,inv)
      est[name][c,'auc']+=np.r_[v,b]/(9*nr)
      op,bo=operating_metrics(y,p,th,counts,inv)
      for j,met in enumerate(['sensitivity','specificity']):
       est[name][c,met]+=np.r_[op[j],bo[:,j]]/(9*nr)
     for k in [0,100,400]:
      mask=(mag==k) if k else np.ones(len(y),bool)
      a=y[mask];q=p[mask];pos=q>=.5
      def ece(x,z):return abs(np.bincount(np.minimum((x*15).astype(int),14),weights=x-z)).sum()/len(x)
      s=pos[a==1].mean();t=1-pos[a==0].mean()
      runs.append([name,fold,seed,c,r,k,len(a),sum(a),roc_auc_score(a,q),s,t,(s+t)/2,((q-a)**2).mean(),ece(np.maximum(q,1-q),pos==a),ece(q,a),-np.log(np.clip(np.where(a,q,1-q),1e-7,1-1e-7)).mean(),(q[a==1]>=th).mean(),(q[a==0]<th).mean()])
  if fold==3:
   for (c,met),v in est[name].items():
    add(name,c,met,v)
    if met=='auc':
     ref=saved['metrics'][c]['auc']
     assert np.allclose([v[0],*np.quantile(v[1:],[.025,.975])],[ref[k] for k in ('estimate','low','high')],atol=1e-8,rtol=0)
 print(fold,flush=True)
for name,z in est.items():
 for c,met in z:
  delta=est['proposed'][c,met]-z[c,met]
  add(name,c,'proposed_minus_'+met,delta)
  if met=='auc':add(name,c,'retention_difference',delta-est['proposed']['reference',met]+z['reference',met])
pd.DataFrame(intervals).to_csv(out/'paired.csv',index=False)
pd.DataFrame(thresholds,columns='model fold seed threshold validation_sensitivity'.split()).to_csv(out/'thresholds.csv',index=False)
df=pd.DataFrame(runs,columns='model fold seed condition realization mag n positives auc sensitivity specificity balanced brier confidence_ece probability_ece nll targeted_sensitivity targeted_specificity'.split())
df.to_csv(out/'per_run.csv',index=False)
df.drop(columns=['fold','seed','realization','n','positives']).groupby(['model','condition','mag']).mean().to_csv(out/'means.csv')

df.query("model=='proposed' and mag>0 and condition in ['severe','blur','low']").groupby(['condition','fold','mag'])[['auc','sensitivity','specificity']].mean().to_csv(out/'magnification_folds.csv')
