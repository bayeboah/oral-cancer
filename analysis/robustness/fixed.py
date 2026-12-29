from pathlib import Path
import pandas as pd, numpy as np, csv
out=Path(__file__).resolve().parent
C=pd.read_csv(out/'confidence_counts.csv')
Y=[]
for row in C[C.threshold==.99].itertuples():
 a='context' if row.arm=='proposed' else 'extension/'+row.arm
 file=Path(f'results/quality/{a}/{row.dataset}/f{row.fold}/s{row.seed}/assessment/predictions_{row.condition}_r{row.draw}.csv')
 with file.open(encoding='utf8') as stream:
  rd=csv.reader(stream);next(rd)
  _,y,p,_=zip(*rd)
 y=np.array(y,int);p=np.array(p,float);err=((p>=.5)!=y)
 conf=np.maximum(p,1-p)
 assert (conf>=.99).sum()==row.kept and err[conf>=.99].sum()==row.errors
 ix=np.argsort(-conf)
 for target in [.5,.8,1.]:
  k=target*len(ix);cut=conf[ix[int(np.ceil(k))-1]]
  w=(conf>cut).astype(float);w[conf==cut]=(k-w.sum())/(conf==cut).sum()
  assert abs(w.sum()-k)<1e-8
  Y.append([row.dataset,row.arm,row.fold,row.seed,row.condition,row.draw,target,(err*w).sum()/k])
keys=['dataset','arm','fold','seed','condition','draw']
Z=pd.DataFrame(Y,columns=keys+['coverage','risk'])
old=pd.read_csv('analysis/diagnostics/risk_runs.csv')
old=old[old.rule.isin(['0.5','0.8','1.0'])]
old=old.assign(coverage=old.rule.astype(float))
ref=old.condition=='reference'
assert (old.loc[ref,'draw']==old.loc[ref,'seed']-1).all()
old.loc[ref,'draw']=0
t=Z.merge(old,on=keys+['coverage'],validate='1:1')
assert len(t)==len(Z)==4536
np.testing.assert_allclose(t.risk_x,t.risk_y,atol=1e-10)
Z.to_csv(out/'fixed_coverage.csv',index=False)
W=pd.concat([Z[Z.fold!=f].groupby(['dataset','arm','condition','coverage'],as_index=False).risk.mean().assign(omitted=f) for f in range(4)])
W.to_csv(out/'fixed_coverage_summary.csv',index=False)
print(W.query("arm=='proposed' and condition in ['low','low_light'] and coverage!=0.8").pivot(index=['dataset','condition','omitted'],columns='coverage',values='risk'))
