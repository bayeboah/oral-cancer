"""Paired conditional bootstrap of quality-v2 retention. Run with Python and NumPy."""
import csv, json, hashlib, subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
root=out.parent.parent
commit='a815bde'
arms=['proposed','reference_only','ablation_no_consistency']
conditions=['reference','low','mild','moderate','severe','blur','noise','jpeg','low_light','colour']
metrics=['auc','sensitivity','specificity','balanced_accuracy','brier']
B=5000
files=0
rows=[]
folds=[]
saved=json.loads((root/'analysis/comparisons/q2_comparisons.json').read_bytes())['datasets']
tree=json.loads(Path('analysis/prediction_blobs.json').read_bytes())

def score(p,y,g,w):
    # Each ordered group pair contributes its Mann-Whitney wins plus half ties.
    pos=y==1
    neg=~pos
    n=w.shape[1]
    def total(mask):
        return w@np.bincount(g[mask],minlength=n)
    P,N=total(pos),total(neg)
    assert min(P.min(),N.min())>0
    wins=np.zeros((n,n))
    for j in np.unique(g[neg]):
        v=np.sort(p[neg & (g==j)])
        a,b=[np.searchsorted(v,p[pos],side=s) for s in ('left','right')]
        wins[:,j]=np.bincount(g[pos],weights=(a+b)*.5,minlength=n)
    auc=((w@wins)*w).sum(1)/(P*N)
    se=total(pos & (p>=.5))/P
    sp=total(neg & (p<.5))/N
    br=(w@np.bincount(g,weights=(p-y)**2,minlength=n))/(P+N)
    return np.stack([auc,se,sp,(se+sp)/2,br],axis=1)

def ci(x):
    return np.array([x[0],*np.quantile(x[1:],[.025,.975])])

def check(x,r):
    np.testing.assert_allclose(ci(x),[r[k] for k in ('estimate','low','high')],atol=1e-8,rtol=0)

for ds in ['alexandria','orchid']:
    rng=np.random.default_rng(2026)
    z=np.zeros((3,3,10,B+1,len(metrics)))
    for f in range(3):
        m=json.loads((root/f'training/cv_manifests_v1/{ds}/fold{f+1}.json').read_bytes())
        paths=m['test']
        labels=np.array([int(m['inventory'][k]['label']=='OSCC') for k in paths])
        groups=[m['group_ids'][k] for k in paths]
        unique,g=np.unique(groups,return_inverse=True)
        strata=defaultdict(list)
        for j in range(len(unique)):
            strata[tuple(sorted(set(labels[g==j])))].append(j)
        w=np.ones((B+1,len(unique)))
        for members in strata.values():
            L=len(members)
            w[1:,members]=rng.multinomial(L,np.ones(L)/L,B)
        for i,arm in enumerate(arms):
            base=root/'results/quality'/('context' if i==0 else 'extension/'+arm)/ds
            for s in (1,2,3):
                d=base/f'f{f+1}/s{s}/assessment'
                rec=json.loads((d/'evaluation.json').read_bytes())
                assert rec['complete'] and len(rec['entries'])==28
                for c,cond in enumerate(conditions):
                    R=3 if c else 1
                    for r in range(R):
                        e=rec['entries'][f'{cond}_r{r}']
                        path=d/e['file']
                        raw=path.read_bytes()
                        assert hashlib.sha256(raw).hexdigest()==e['sha256']
                        assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==tree[path.relative_to(root).as_posix()],path
                        records=list(csv.DictReader(raw.decode().splitlines()))
                        assert [a['file'] for a in records]==paths
                        assert [a['group'] for a in records]==groups
                        assert np.array_equal([int(a['y_true']) for a in records],labels)
                        p=np.array([float(a['y_prob']) for a in records])
                        assert np.all((p>=0)&(p<=1))
                        z[f,i,c]+=score(p,labels,g,w)/(3*R)
                        files+=1
        print(ds,f+1,files,flush=True)
    avg=z.mean(axis=0)
    for i,j in [(0,1),(2,1),(0,2)]:
        ref=saved[ds]['no_consistency_minus_reference_only'] if i==2 else saved[ds]['proposed_minus_comparator'][arms[j]]
        for c,cond in enumerate(conditions):
            for h,metric in enumerate(metrics):
                a,b=avg[i,:,:,h],avg[j,:,:,h]
                check(a[c]-b[c],ref[cond][metric])
                if not c: continue
                delta=(a[c]-a[0])-(b[c]-b[0])
                rows.append([ds,arms[i],arms[j],cond,metric,a[0,0],a[c,0],b[0,0],b[c,0],a[c,0]-a[0,0],b[c,0]-b[0,0],*ci(delta),*ci(a[c]-b[c])])
                u=z[:,i,:,0,h]-z[:,j,:,0,h]
                folds.append([ds,arms[i],arms[j],cond,metric,*(u[:,c]-u[:,0])])
    print(ds,'all matched',flush=True)
assert files==1512
for name,fields,data in [('retention','ref_A degraded_A ref_B degraded_B change_A change_B did lo95 hi95 degraded_gap gap_lo95 gap_hi95',rows),('folds','fold1 fold2 fold3',folds)]:
    with (out/(name+'.csv')).open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('dataset A B condition metric '+fields).split())
        writer.writerows(data)
