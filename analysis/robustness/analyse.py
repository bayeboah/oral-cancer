"""Run after verify.py. All rates are fractions, not percentages."""
from pathlib import Path
import pandas as pd, numpy as np, subprocess,io
out=Path(__file__).resolve().parent
def save(x,n): x.to_csv(out/(n+'.csv'),index=False)
def load(name):return pd.read_csv(out/(name+'.csv'))
def report(n):return pd.read_csv('results/lighting/'+n+'.csv')
D=['dataset','arm'];F=D+['fold','seed'];K=F+['condition','draw'];J=D+['condition']
M=['auc','sensitivity','specificity','balanced_accuracy','brier','risk','confident_error']
R=load('draw_metrics')
P,B,N='proposed','reference_only','ablation_no_consistency'
T=R.groupby(F+['condition'],as_index=False)[M].mean()
assert len(T)==1620
def variability(t,keys,metrics,name):
 g=t.groupby(keys,as_index=False)[metrics].agg(['mean','median','min','max','std'])
 g.columns=['_'.join(filter(None,x)) for x in g.columns]
 save(g,name)
def omit(t,keys,metrics,name):
 frames=[]
 for f in [1,2,3]:
  a=t[t.fold!=f].groupby(keys,as_index=False)[metrics].mean();a['omitted']=f;frames.append(a)
 save(pd.concat(frames),name)
save(T,'fits')
variability(T,J,M,'variation')
variability(T,J+['fold'],M,'within_fold')
variability(T,J+['seed'],M,'by_seed')
omit(T,J,M,'omit_performance')
X=T.set_index(F+['condition'])[M]
chg=X.sub(X.xs('reference',level='condition'),axis=0).reset_index()
assert len(chg)==len(T) and chg.auc.notna().all()
contrasts=[]
for a,b in [(P,B),(N,B),(P,N)]:
 for kind,x in [('gap',T),('retention',chg)]:
  u=x.set_index(F+['condition'])[M]
  diff=(u.xs(a,level='arm')-u.xs(b,level='arm')).reset_index()
  diff['comparison']=a+' minus '+b;diff['kind']=kind;contrasts.append(diff)
ct=pd.concat(contrasts)
L=['dataset','condition','comparison','kind']
save(ct,'contrasts')
omit(ct,L,M,'omit_contrasts')
variability(ct,L,M,'contrast_summary')
# Verify the earlier reported contrasts
prior=pd.read_csv('analysis/retention/retention.csv')
for r in prior.itertuples():
 v=ct[(ct.dataset==r.dataset)&(ct.condition==r.condition)&(ct.comparison==r.A+' minus '+r.B)&(ct.kind=='retention')]
 assert len(v)==9 and abs(v[r.metric].mean()-r.did)<1e-10
# Stage 2
V=report('draws').query("subset=='all'").copy()
assert len(V)==54*26
H=M[:5]+['confident_error','ece']
U=V.groupby(F+['view'])[H].mean()
def view(v):return U.xs(v,level='view')
I=(view('both')+view('ref')-view('brightness')-view('contrast')).reset_index()
assert len(I)==54
save(I,'interaction')
variability(I,D,H,'interaction_summary')
omit(I,D,H,'omit_interaction')
boot=report('bootstrap')
for r in boot.query("subset=='all' and kind=='joint_minus_additive'").itertuples():
 if r.metric in H:assert abs(I[(I.dataset==r.dataset)&(I.arm==r.arm_or_pair)][r.metric].mean()-r.estimate)<1e-10
q=V[V.view.isin(['both','ref','main_ref'])].copy()
q['condition']=q.view.map({'both':'low_light','ref':'reference','main_ref':'low'})
q['tag']=q.view+np.where(q.view=='both',q.draw.astype(str),'')
a=report('replication').rename(columns={'view':'tag'})
re=q.merge(a,on=F+['tag'],validate='1:1').merge(R,on=K,validate='1:1',suffixes=('_replay','_orig'))
assert len(re)==270 and re.n.sum()==442305
delta=M[:5]+['confident_error']
for m in delta:re[m+'_delta']=re[m+'_replay']-re[m+'_orig']
save(re[K+['n','flips','maximum','mae']+[m+'_delta' for m in delta]],'replay')
# Selective errors
C=load('confidence_counts')
C['coverage']=C.kept/C.n;C['risk']=C.errors/C.kept;C['mass']=C.errors/C.n
def confidence(x):
 return dict(evaluations=len(x),zero=int((x.kept==0).sum()),coverage=x.coverage.mean(),min_cov=x.coverage.min(),max_cov=x.coverage.max(),mean_run_risk=x.risk.mean(),ratio=x.mass.sum()/x.coverage.sum() if x.kept.sum() else np.nan,pooled=x.errors.sum()/x.kept.sum() if x.kept.sum() else np.nan,kept=x.kept.sum(),errors=x.errors.sum(),fn=x.fn.sum())
def calc(data,keys):
 return pd.DataFrame([{**dict(zip(keys,k)),**confidence(x)} for k,x in data.groupby(keys)])
Q=J+['threshold']
Y=calc(C,Q)
save(Y,'confidence')
save(calc(C,Q+['fold','seed']),'confidence_by_fit')
save(pd.concat([calc(C[C.fold!=f],Q).assign(omitted=f) for f in [1,2,3]]),'omit_confidence')
old=pd.read_csv('analysis/diagnostics/risk.csv').query("rule=='at99'")
match=Y[Y.threshold==.99].merge(old,on=J,suffixes=('','_old'))
assert len(match)==60
np.testing.assert_allclose(match.ratio,match.weighted_risk,atol=1e-10,equal_nan=True)
# Matched proxy groups
G=load('resolution_draws')
Z=G.pivot(index=K+['proxy'],columns='size',values=['specificity','fields']).dropna()
Z.columns=['_'.join(c) for c in Z.columns]
Z=Z.reset_index()
Z['gap']=Z.specificity_2048x1536-Z.specificity_1280x960
assert Z.proxy.nunique()==2
save(Z,'within_group')
variability(Z,J+['proxy'],['specificity_1280x960','specificity_2048x1536','gap'],'within_group_summary')
print('PASS',len(prior),'retention contrasts',len(re),'replay rows',len(I),'lighting fits')
