from verify import *
from scipy.stats import rankdata
def div(a,b):return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)
def scores(p,y):
 n=y.sum();l=len(y)-n
 auc=(rankdata(p,axis=1)[:,y].sum(1)-n*(n+1)/2)/(n*l) if n*l else np.full(len(p),np.nan)
 h=p>=.5;err=h!=y;conf=np.maximum(p,1-p)
 se=div(h[:,y].sum(1),n);sp=div((~h[:,~y]).sum(1),l)
 return np.stack([auc,se,sp,(se+sp)/2,((p-y)**2).mean(1),err.mean(1),(err&(conf>=.99)).mean(1)],1)
def groupscore(p,y,g):
 u,ii=np.unique(g,return_inverse=True);n=len(u)
 P=np.bincount(ii[y],minlength=n);N=np.bincount(ii[~y],minlength=n)
 W=np.ones((n+1,n));W[:n]-=np.eye(n)
 T=[]
 for v in p:
  wins=np.zeros((n,n))
  for j in np.where(N>0)[0]:
   neg=np.sort(v[(ii==j)&~y])
   wins[:,j]=np.bincount(ii[y],weights=sum(np.searchsorted(neg,v[y],side=s) for s in ['left','right'])/2,minlength=n)
  TP=np.bincount(ii[y&(v>=.5)],minlength=n);TN=np.bincount(ii[~y&(v<.5)],minlength=n)
  a=div(((W@wins)*W).sum(1),(W@P)*(W@N));se=div(W@TP,W@P);sp=div(W@TN,W@N)
  macro=[np.nanmean(div(wins,np.outer(P,N))),np.nanmean(div(TP,P)),np.nanmean(div(TN,N))]
  T.append(np.vstack([np.stack([a,se,sp],1),macro,np.stack([div(wins.diagonal(),P*N),div(TP,P),div(TN,N)],1)]))
 return u,np.mean(T,axis=0)
def save(name,rows,cols):pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False)
fields=pd.read_csv(out/'fields.csv')
fold=[];influence=[];res=[];runs=[];checks=[];trans=[]
for d in datasets:
 df=fields[fields.dataset==d];sizes=dict(zip(df.file,df.stratum))
 for f in [1,2,3]:
  z=df[df.fold==f];y=z.label.values=='OSCC';g=z.group.values
  m=load(d,f);counts=Counter((sizes[k],m['inventory'][k]['label']) for k in m['train'])
  pred=np.array([(counts[t,'OSCC']+1)/(counts[t,'OSCC']+counts[t,'Normal']+2) for t in z.stratum])
  res.append([d,f,*scores(pred[None],y)[0]])
  for arm in arms:
   raw=np.load(out/f'{d}_{f}_{arm}.npy')
   for j,c in enumerate(conds):
    p=raw[:,0] if j==0 else raw[:,3*j-2:3*j+1].reshape(-1,len(y))
    key=[d,f,arm,c]
    for t in ['all',*sorted(set(z.stratum))]:
     mask=np.ones(len(y),bool) if t=='all' else z.stratum.values==t
     Y=y[mask];G=g[mask];V=p[:,mask];S=scores(V,Y)
     fold.append([*key,t,(~Y).sum(),Y.sum(),len(set(G[~Y])),len(set(G[Y])),*S.mean(0)])
     if t=='all' or (d=='orchid' and t=='1280x960'):
      for i,row in enumerate(S):runs.append([*key,t,i//(3 if j else 1)+1,i%3,*row])
     if arm in arms[:3] and (t=='all' or (d=='orchid' and t=='1280x960' and Y.sum() and (~Y).sum())):
      u,q=groupscore(V,Y,G)
      np.testing.assert_allclose(q[len(u)],S.mean(0)[:3],atol=1e-10)
      for (method,group),row in zip([('omit',k) for k in u]+[('all','-'),('equal','-')]+[('single',k) for k in u],q):
       influence.append([*key,t,method,group,*row,(row[1]+row[2])/2])
    if j and arm in arms[:3]:
     ref=np.repeat(raw[:,0],3,0)
     for label in [0,1]:
      a=(ref[:,y==label]>=.5)==label;b=(p[:,y==label]>=.5)==label
      trans.append([*key,label,(a&~b).mean(),(~a&b).mean(),(a&b).mean(),(~a&~b).mean()])
  print(d,f,flush=True)
prefix='dataset fold arm condition '
metrics='auc sensitivity specificity balanced_accuracy brier risk confident_error'
save('folds',fold,prefix+'stratum normal oscc normal_groups oscc_groups '+metrics)
save('runs',runs,prefix+'stratum seed draw '+metrics)
save('metadata_only',res,'dataset fold '+metrics)
save('influence',influence,prefix+'stratum method group auc sensitivity specificity balanced_accuracy')
save('transitions',trans,prefix+'label correct_to_wrong wrong_to_correct both_correct both_wrong')
F=pd.read_csv(out/'folds.csv')
for (d,arm),v in F[F.stratum=='all'].groupby(['dataset','arm']):
 ref=read(base(arm,d)/'summary/statistics.json')['metrics']
 for c,x in v.groupby('condition'):
  for h in metrics.split()[:5]:
   checks.append([d,arm,c,h,x[h].mean(),ref[c][h]['estimate']])
save('checks',checks,'dataset arm condition metric computed saved')
assert max(abs(x[-1]-x[-2]) for x in checks)<1e-7

