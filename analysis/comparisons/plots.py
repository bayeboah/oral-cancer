from pathlib import Path
import numpy as np,pandas as pd, matplotlib as mpl,matplotlib.pyplot as plt,io,subprocess
from matplotlib.lines import Line2D
base=Path('figures')
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':'#16394e','axes.titlesize':10,'text.color':'#16394e','xtick.color':'#214559','ytick.color':'#214559','xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
arms=['reference_only','ablation_no_consistency','proposed']
colors=['#586480','#00766c','#bb4918']
labels=['Reference-only','Paired','Paired + JS']
data=['alexandria','orchid']
def legs(f):
 f.legend(handles=[Line2D([0],[0],color=c,marker=m,ms=5,lw=1.4,label=l) for m,c,l in zip('os^',colors,labels)],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.005))
def done(f,i):
 for ext in ['png','pdf']:f.savefig(base/f'Fig{i}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.06)
 plt.close(f)
def axes(ax,axis='x'):
 ax.set_axisbelow(True);ax.grid(axis=axis,color='#d6e0e4',linewidth=.65)
x=pd.read_csv('analysis/robustness/fits.csv')
cond='reference low mild moderate severe blur noise jpeg low_light colour'.split()
f,aa=plt.subplots(2,2,figsize=(7.4,5.6),sharey=True)
f.subplots_adjust(left=.11,right=.98,wspace=.13,hspace=.28,top=.88,bottom=.05)
for row,metric in enumerate(['auc','balanced_accuracy']):
 for j,d in enumerate(data):
  ax=aa[row,j];axes(ax);ax.set_title('ABCD'[2*row+j]+'   '+['Alexandria','ORCHID'][j]+'  ·  '+['ROC AUC','Balanced accuracy'][row])
  for k,a in enumerate(arms):
   z=x[(x.arm==a)&(x.dataset==d)].groupby('condition')[metric].mean().reindex(cond)
   assert z.notna().all()
   ax.scatter(z,np.arange(10)+(k-1)*.22,c=colors[k],marker='os^'[k],s=21)
  ax.set_yticks(range(10),['Reference','Main','Mild','Moderate','Severe','Blur','Noise','JPEG','Low light','Colour']);ax.set_ylim(9.55,-.55)
  ax.set_xticks(np.arange(.5,1.01,.1));ax.set_xlim(.48,1.017)
  for y in [1.5,4.5]:ax.axhline(y,c='#bbcbd2',lw=.65)
legs(f);done(f,2)
v=pd.read_csv('results/lighting/runs.csv').query("subset=='all'")
f,aa=plt.subplots(2,2,figsize=(7.45,5.15),sharey=True)
f.subplots_adjust(left=.105,right=.98,wspace=.13,hspace=.30,top=.865,bottom=.065)
for row,metric in enumerate(['sensitivity','specificity']):
 for j,d in enumerate(data):
  ax=aa[row,j];axes(ax);ax.set_title('ABCD'[2*row+j]+'   '+['Alexandria','ORCHID'][j]+'  ·  '+metric.title()+' (%)')
  for n,view in enumerate(['ref','brightness','contrast','centered','both']):
   for k,a in enumerate(arms):
    w=v[(v.arm==a)&(v.dataset==d)&(v.view==view)][metric].values*100
    assert len(w)==9
    y=n+(k-1)*.245
    ax.scatter(w,y+np.linspace(-.059,.059,9),s=10,marker='os^'[k],alpha=.57,c=colors[k])
    ax.plot(np.median(w),y,marker='|',ms=8,mew=1.7,c='#0a1b29')
  ax.set_yticks(range(5),['Reference','Offset','Scaling','Centred','Combined']);ax.set_ylim(4.45,-.45);ax.set_xlim(-3,103);ax.set_xticks(range(0,101,20))
  for n in range(4):ax.axhline(n+.5,c='#dae3e7',lw=.65)
legs(f);done(f,3)
b=pd.read_csv('analysis/diagnostics/bins.csv').query("type=='oscc'")
r=pd.read_csv('analysis/diagnostics/risk.csv');r['c']=pd.to_numeric(r.rule,errors='coerce')
f,aa=plt.subplots(2,4,figsize=(7.8,4.4),sharey=True)
f.subplots_adjust(left=.075,right=.98,wspace=.2,hspace=.6,top=.83,bottom=.11)
for j,d in enumerate(data):
 for col in range(4):
  cc=['low','low_light'][col%2]
  ax=aa[j,col];axes(ax,'both')
  ax.set_title('ABCDEFGH'[4*j+col]+'  '+['Main','Low light'][col%2],size=9.5)
  if col==0:ax.set_ylabel(['Alexandria','ORCHID'][j]+'\nObserved OSCC')
  if col==2:ax.set_ylabel('Error')
  if col<2:ax.plot([0,1],[0,1],ls='--',color='#83939d',lw=.85)
  ax.set_xlabel('OSCC probability' if col<2 else 'Coverage')
  for k,a in enumerate(arms):
   t=b if col<2 else r
   h=t[(t.dataset==d)&(t.arm==a)&(t.condition==cc)]
   if col<2:ax.scatter(h.mean_predicted,h.observed,c=colors[k],alpha=.82,marker='os^'[k],s=8+35*h.mass)
   else:
    h=h.dropna(subset=['c']).sort_values('c')
    ax.plot(h.c,h.risk,c=colors[k],marker='os^'[k],ms=3,lw=1.2)
  ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.set_xlim(-.045,1.045);ax.set_ylim(-.055,1.055)
legs(f);done(f,4)

