from pathlib import Path
import numpy as np, pandas as pd, json,csv,hashlib,struct,subprocess,itertools
from collections import Counter
out=Path(__file__).resolve().parent
root=out.parent.parent
def read(p):return json.loads((root/p).read_bytes())
arms=['proposed','reference_only','ablation_no_consistency','ablation_no_context','ablation_no_wavelet','efficientnet_b0','mobilenetv3_small','resnet18','shufflenetv2_x0_5']
conds='reference low mild moderate severe blur noise jpeg low_light colour'.split()
datasets=['alexandria','orchid']
def base(a,d):return root/'results/quality'/('context' if a=='proposed' else 'extension/'+a)/d
def load(d,f):return read(f'training/cv_manifests_v1/{d}/fold{f}.json')
if __name__=='__main__':
 tree=json.loads(Path('analysis/prediction_blobs.json').read_bytes())
 log=[];fields=[]
 for d in datasets:
  seen=set();dim={}
  for f in (1,2,3):
   m=load(d,f);ks=m['test'];inv=m['inventory'];gr=m['group_ids']
   for fn in [lambda k:k,lambda k:gr[k],lambda k:inv[k]['pixel_sha256'],lambda k:inv[k]['sha256']]:
    parts=[set(map(fn,m[t])) for t in ['train','val','test']]
    assert not any(a&b for a,b in itertools.combinations(parts,2))
   assert not seen.intersection(ks) and len(ks)==len(set(ks))
   seen.update(ks)
   y=[int(inv[k]['label']=='OSCC') for k in ks];g=[gr[k] for k in ks]
   for k in ks:
    if d=='orchid':
     with (root/'data/processed_train'/k).open('rb') as h:
      b=h.read(24);assert b[:8]==b'\x89PNG\r\n\x1a\n'
      dim[k]='%dx%d'%struct.unpack('>II',b[16:])
    else:dim[k]=str(inv[k]['magnification'])+'x'
    fields.append([d,f,k,inv[k]['label'],gr[k],dim[k]])
   for a in arms:
    preds=[]
    for s in (1,2,3):
     path=base(a,d)/f'f{f}/s{s}/assessment';rec=read(path/'evaluation.json')
     assert rec['complete'] and len(rec['entries'])==28
     for c in conds:
      for r in range(1 if c=='reference' else 3):
       e=rec['entries'][f'{c}_r{r}'];file=path/e['file'];raw=file.read_bytes();rel=file.relative_to(root).as_posix()
       assert hashlib.sha256(raw).hexdigest()==e['sha256']
       assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==tree[rel],rel
       rows=list(csv.reader(raw.decode().splitlines()));assert rows.pop(0)==['file','y_true','y_prob','group']
       keys,labels,scores,groups=zip(*rows)
       assert list(keys)==ks and list(groups)==g and list(map(int,labels))==y
       p=np.array(scores,float);assert ((p>=0)&(p<=1)).all()
       preds.append(p);log.append([rel,e['sha256'],len(p)])
    np.save(out/f'{d}_{f}_{a}.npy',np.array(preds).reshape(3,28,-1))
   print(d,f,len(log),flush=True)
  assert seen==set(m['train']+m['val']+m['test'])
 assert len(log)==4536
 pd.DataFrame(log,columns=['path','sha256','fields']).to_csv(out/'audit.csv',index=False)
 pd.DataFrame(fields,columns=['dataset','fold','file','label','group','stratum']).to_csv(out/'fields.csv',index=False)

