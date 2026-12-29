from verify import *
fields=pd.read_csv(out/'fields.csv')
risk=[];bins=[];prob=[];eces=[]
for d in datasets:
 for f in [1,2,3]:
  z=fields[(fields.dataset==d)&(fields.fold==f)];y=z.label.values=='OSCC'
  for arm in arms[:3]:
   raw=np.load(out/f'{d}_{f}_{arm}.npy')
   for j,c in enumerate(conds):
    block=raw[:,0] if j==0 else raw[:,3*j-2:3*j+1].reshape(-1,len(y))
    for i,p in enumerate(block):
     key=[d,f,arm,c,i//(3 if j else 1)+1,i%3]
     conf=np.maximum(p,1-p);err=(p>=.5)!=y
     for label in [0,1]:
      v=p[y==label];prob.append([*key,label,v.mean(),*np.quantile(v,[.1,.25,.5,.75,.9])])
     for mode,v,target in [('confidence',conf,~err),('oscc',p,y)]:
      b=np.minimum((v*15).astype(int),14)
      counts,X,Y=[np.bincount(b,weights=w,minlength=15) for w in (None,v,target)]
      eces.append([*key,mode,np.abs(X-Y).sum()/len(y)])
      for k in np.where(counts>0)[0]:bins.append([*key,mode,k,counts[k]/len(y),X[k]/len(y),Y[k]/len(y)])
     order=np.argsort(-conf);n=len(y)
     for t in [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1.,'at99','at95','at90']:
      if isinstance(t,str):w=(conf>=int(t[2:])/100).astype(float)
      else:
       cut=conf[order[int(np.ceil(t*n))-1]]
       w=(conf>cut).astype(float);tie=conf==cut;w[tie]=(t*n-w.sum())/tie.sum()
      risk.append([*key,t,w.mean(),(w*err).mean(),w[y].mean(),w[~y].mean(),(w[y]*err[y]).mean(),(w[~y]*err[~y]).mean(),(w*err).sum()/w.sum() if w.sum() else np.nan])
prefix='dataset fold arm condition seed draw '
for name,data,cols in [('probability',prob,'label mean p10 p25 median p75 p90'),('ece',eces,'type error'),('bins',bins,'type bin mass score_mass observed_mass'),('risk',risk,'rule coverage error_mass positive_coverage negative_coverage fn_per_positive fp_per_negative risk')]:
 a=pd.DataFrame(data,columns=(prefix+cols).split())
 a.to_csv(out/(name+'_runs.csv'),index=False)
 idx=['dataset','arm','condition']+{'bins':['type','bin'],'risk':['rule'],'probability':['label'],'ece':['type']}[name]
 if name=='bins':
  a=a.groupby(idx)[['mass','score_mass','observed_mass']].sum().reset_index()
  a['mean_predicted']=a.score_mass/a.mass;a['observed']=a.observed_mass/a.mass
  a['mass']/=np.where(a.condition=='reference',9,27)
  a=a.drop(columns=['score_mass','observed_mass'])
 else:
  a=a.drop(columns=['fold','seed','draw']).groupby(idx).mean().reset_index()
  if name=='risk':
   a['weighted_risk']=a.error_mass/a.coverage
   a['retained_sensitivity']=1-a.fn_per_positive/a.positive_coverage
   a['retained_specificity']=1-a.fp_per_negative/a.negative_coverage
 a.to_csv(out/(name+'.csv'),index=False)

