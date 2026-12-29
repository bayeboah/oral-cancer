from verify import *
from PIL import Image
from verify import *
from scipy.stats import rankdata
def div(a,b):return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)
def scores(p,y):
 n=y.sum();l=len(y)-n
 auc=(rankdata(p,axis=1)[:,y].sum(1)-n*(n+1)/2)/(n*l) if n*l else np.full(len(p),np.nan)
 h=p>=.5;err=h!=y;conf=np.maximum(p,1-p)
 se=div(h[:,y].sum(1),n);sp=div((~h[:,~y]).sum(1),l)
 return np.stack([auc,se,sp,(se+sp)/2,((p-y)**2).mean(1),err.mean(1),(err&(conf>=.99)).mean(1)],1)

fields=pd.read_csv(out/'fields.csv')
x=fields[fields.dataset=='alexandria'].copy()
def size(k):
 with Image.open(root/'data/alexandria'/k) as im:return '%dx%d'%im.size
x['size']=x.file.map(size)
print(x.groupby(['size','label']).size().sort_values().tail(10))
x.groupby(['size','label','stratum']).size().reset_index(name='n').to_csv(out/'alex_sizes.csv',index=False)
stats=[]
for f in [1,2,3]:
 m=load('alexandria',f)
 for features in [['size'],['size','stratum']]:
  train=x[x.file.isin(m['train'])];test=x[x.fold==f]
  freq=train.groupby(features).label.apply(lambda l:((l=='OSCC').sum()+1)/(len(l)+2))
  p=test.join(freq.rename('prob'),on=features).prob.fillna(.5).values
  stats.append([f,'+'.join(features),*scores(p[None],test.label.values=='OSCC')[0]])
print(stats)
pd.DataFrame(stats,columns='fold features auc sensitivity specificity balanced_accuracy brier risk confident_error'.split()).to_csv(out/'alex_metadata.csv',index=False)
summary=[]
for f in [1,2,3]:
 z=fields[(fields.dataset=='orchid')&(fields.fold==f)]
 for a in arms[:3]:
  raw=np.load(out/f'orchid_{f}_{a}.npy')
  for j,c in enumerate(conds):
   p=raw[:,0] if j==0 else raw[:,3*j-2:3*j+1].reshape(-1,len(z))
   for (group,t),v in z[z.label=='Normal'].groupby(['group','stratum']):
    b=p[:,z.file.isin(v.file).values]
    summary.append([f,a,c,group,t,len(v),(b>=.5).sum(1).mean(),(b<.5).mean()])
b=pd.DataFrame(summary,columns='fold arm condition group size n mean_fp specificity'.split())
b.to_csv(out/'normal_errors.csv',index=False)
print(b.query("arm=='proposed' and condition=='low'").groupby('size')[['n','mean_fp']].sum())

