from verify import *
def get(k):return pd.read_csv(out/(k+'.csv'))
I=get('influence');F=get('folds');R=get('runs')
def compare(df,idx):
 q=df.set_index(idx+['arm','condition'])[['auc','sensitivity','specificity','balanced_accuracy']].unstack('condition')
 x=q.sub(q.xs('reference',level=1,axis=1).reindex(columns=q.columns.get_level_values(0)).values)
 L=[]
 for a,b in [(arms[0],arms[1]),(arms[2],arms[1]),(arms[0],arms[2])]:
  v=(x.xs(a,level='arm')-x.xs(b,level='arm'))
  for c in conds[1:]:
   u=v.xs(c,level=1,axis=1).reset_index()
   u['A']=a;u['B']=b;u['condition']=c
   L.append(u)
 return pd.concat(L,ignore_index=True)
idx=['dataset','fold','stratum']
V=compare(I,idx+['method','group'])
Q=compare(F,idx)
U=compare(R.groupby(idx+['seed','arm','condition']).mean(numeric_only=True).reset_index(),idx+['seed'])
for a,name in [(V,'influence_did'),(Q,'fold_did'),(U,'seed_did')]:a.to_csv(out/(name+'.csv'),index=False)
M=['auc','sensitivity','specificity','balanced_accuracy']
summary=[]
for (d,c,a,b),z in V.query("stratum=='all'").groupby(['dataset','condition','A','B']):
 allf=z[z.method=='all'].set_index('fold')[M]
 macro=z[z.method=='equal'][M].mean()
 omit=z[z.method=='omit'].set_index('fold')[M]
 om=(omit-allf.loc[omit.index])/3+allf.mean()
 for h in M:
  summary.append([d,c,a,b,h,allf[h].mean(),macro[h],om[h].min(),om[h].max(),allf[h].min(),allf[h].max()])
summ=pd.DataFrame(summary,columns='dataset condition A B metric did equal_groups omit_min omit_max fold_min fold_max'.split())
old=pd.read_csv(root/'analysis/retention/retention.csv')
test=summ.merge(old,on=['dataset','condition','A','B','metric'])
assert len(test)==216 and np.max(abs(test.did_x-test.did_y))<1e-9
summ.to_csv(out/'robustness.csv',index=False)
T=get('fields')
T['grade']=T.file.str.extract('OSCC/([a-zA-Z]+)_')
print(T.grade.value_counts())
grades=[]
for f in (1,2,3):
 z=T[(T.dataset=='orchid')&(T.fold==f)]
 for a in arms[:3]:
  raw=np.load(out/f'orchid_{f}_{a}.npy')
  for j,c in enumerate(conds):
   p=raw[:,0] if j==0 else raw[:,3*j-2:3*j+1].reshape(-1,len(z))
   for (grade,size),v in pd.concat([z,z.assign(stratum='all')]).groupby(['grade','stratum']):
    b=p[:,z.file.isin(v.file).values]
    grades.append([f,a,c,grade,size,len(v),v.group.nunique(),(b>=.5).mean(),b.mean()])
pd.DataFrame(grades,columns='fold arm condition grade size n groups sensitivity mean_probability'.split()).to_csv(out/'grade.csv',index=False)

