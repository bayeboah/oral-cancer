"""Stage 3A, read-only inputs. Run from repository root with Python 3, numpy, scipy, pandas."""
from pathlib import Path
import pandas as pd, numpy as np, subprocess, csv, hashlib,io,json
from scipy.stats import rankdata
out=Path(__file__).resolve().parent
def save(x,n): x.to_csv(out/(n+'.csv'),index=False)
def report(n):return pd.read_csv('results/lighting/'+n+'.csv')
tree=json.loads(Path('analysis/prediction_blobs.json').read_bytes())
F=pd.read_csv('analysis/diagnostics/fields.csv')
assert len(F)==9829 and not F.duplicated(['dataset','file']).any()
A=['proposed','reference_only','ablation_no_consistency']
K=['dataset','arm','fold','seed','condition','draw']
M=['auc','sensitivity','specificity','balanced_accuracy','brier','risk','confident_error']
obs=[];C=[];G=[];nfiles=0
for (d,f),z in F.groupby(['dataset','fold']):
 m=json.loads(Path(f'training/cv_manifests_v1/{d}/fold{f}.json').read_bytes())
 kk=m['test'];assert kk==z.file.tolist()
 yy=[m['inventory'][k]['label'] for k in kk];gg=[m['group_ids'][k] for k in kk]
 assert yy==z.label.tolist() and gg==z.group.tolist()
 sets=[{m['group_ids'][k] for k in m[t]} for t in ('train','val','test')]
 assert sum(map(len,sets))==len(set.union(*sets))
 y=np.array(yy)=='OSCC';n=len(y);P=y.sum();N=n-P
 masks={(g,r):(z.group.values==g)&(z.stratum.values==r)&~y for g,r in set(zip(z.group[~y],z.stratum[~y]))} if d=='orchid' else {}
 for a in A+['ablation_no_context','ablation_no_wavelet','efficientnet_b0','mobilenetv3_small','resnet18','shufflenetv2_x0_5']:
  path='context' if a=='proposed' else 'extension/'+a
  for s in (1,2,3):
   root=Path(f'results/quality/{path}/{d}/f{f}/s{s}/assessment')
   ev=json.loads((root/'evaluation.json').read_bytes());assert ev['complete'] and len(ev['entries'])==28
   for k,e in ev['entries'].items():
    file=root/e['file'];raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==e['sha256'] and hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==tree[file.as_posix()]
    c,r=k.rsplit('_r',1);key=[d,a,f,s,c,int(r)]
    rows=csv.reader(io.StringIO(raw.decode()));assert next(rows)==['file','y_true','y_prob','group']
    files,labels,probs,groups=zip(*rows)
    assert list(files)==kk and list(groups)==gg and np.array_equal(np.array(labels,int),y)
    p=np.array(probs,float);assert np.all((p>=0)&(p<=1))
    h=p>=.5;err=h!=y;cf=np.maximum(p,1-p)
    se=h[y].mean();sp=1-h[~y].mean();auc=(rankdata(p)[y].sum()-P*(P+1)/2)/(P*N)
    obs.append(key+[auc,se,sp,(se+sp)/2,((p-y)**2).mean(),err.mean(),(err&(cf>=.99)).mean(),n]);nfiles+=1
    if a not in A:continue
    for t in [.9,.95,.99]:
     w=cf>=t;C.append(key+[t,n,w.sum(),err[w].sum(),(w&y).sum(),(w&y&err).sum(),(w&~y&err).sum()])
    for (g,size),mask in masks.items():G.append(key+[g,size,mask.sum(),1-h[mask].mean()])
 print(d,f,nfiles,flush=True)
assert nfiles==4536
R=pd.DataFrame(obs,columns=K+M+['n'])
old=pd.read_csv('analysis/diagnostics/runs.csv').query("stratum=='all'")
def check(x,y,k,metrics):
 assert len(x)==len(y)
 u=x.merge(y,on=k,validate='1:1');assert len(u)==len(x)
 for v in metrics:np.testing.assert_allclose(u[v+'_x'],u[v+'_y'],atol=1e-10,rtol=0)
# Stage 1 assigned draw=seed-1 for the single reference view. Verify before normalising the key.
ref=old.condition=='reference'
assert (old.loc[ref,'draw']==old.loc[ref,'seed']-1).all()
old.loc[ref,'draw']=0
check(R,old,K,M)
save(R,'draw_metrics')
save(pd.DataFrame(C,columns=K+['threshold','n','kept','errors','positive_kept','fn','fp']),'confidence_counts')
save(pd.DataFrame(G,columns=K+['proxy','size','fields','specificity']).sort_values(K+['proxy','size']),'resolution_draws')
print('Verified',R.n.sum(),flush=True)
