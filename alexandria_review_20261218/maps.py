from pathlib import Path
import csv, hashlib, json, sys
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE","1")
import numpy as np
import torch
from torch.nn import functional as F
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import get_config
from cv_evaluate import corruption_seed, transform
from cv_protocol import arguments
from data_loader import PathImageDataset
from model.context_net import MultiStreamWaveletNetContext
TRACKED = {}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def track(path, expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f'Frozen input checksum mismatch: {path}')
    TRACKED[str(path.relative_to(ROOT))] = digest
    return digest

def read_json(path):
    track(path)
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def config_for(dataset, fold=1, seed=1):
    cfg = get_config(arguments(dataset, fold, 'mixed', seed,
                     str(ROOT / 'cv_manifests_v1'), str(ROOT / 'context_study_runs_v1'), 0))
    cfg.train_data_path = str(ROOT / cfg.train_data_path)
    return cfg

def input_view(cfg, rel_path, label, condition):
    # Use the SAME loader as context_assessment.evaluate, including image-path hashing.
    ds = PathImageDataset(cfg.train_data_path, [rel_path], [label],
                          transform(cfg, condition),
                          fixed_seed=corruption_seed(cfg, condition, 0))
    return ds[0][0].unsqueeze(0)

def gradcam_weights(activation, gradient):
    """Common first-gradient Grad-CAM++ implementation, checked against NumPy.

    Spatial activation sum is multiplied by EACH position's gradient cube.
    This is not the old spatial sum of activation * gradient cube.
    As in the reference library, this uses gradient powers, not explicitly
    differentiated second/third derivatives of the full nonlinear classifier.
    """
    square = gradient.square()
    denominator = 2 * square + activation.sum((2, 3), keepdim=True) * square * gradient
    coefficient = square / (denominator + 1e-6)
    coefficient = torch.where(gradient != 0, coefficient, torch.zeros_like(coefficient))
    return (coefficient * gradient.clamp_min(0)).sum((2, 3), keepdim=True)

def attribution(model, image):
    captured = []
    handle = model.stream_fuse.register_forward_hook(lambda _m, _i, out: captured.append(out))
    try:
        logits = model(image)
        feature = captured[0]
        gradient, = torch.autograd.grad(logits[0, 1], feature)
        weights = gradcam_weights(feature.detach(), gradient.detach())
        cam = (weights * feature.detach()).sum(1, keepdim=True).clamp_min(0)
        cam = F.interpolate(cam, image.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
        cam -= cam.min()
        cam /= cam.max() + 1e-7
        probability = float(logits.detach().softmax(1)[0, 1])
        values = cam.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Non-finite attribution values')
        return values, probability, feature.detach().cpu(), gradient.detach().cpu()
    finally:
        handle.remove()

def rgb_image(x):
    return np.rint((x[0].permute(1, 2, 0).numpy() * .5 + .5).clip(0, 1) * 255).astype(np.uint8)

def overlay(rgb, cam):
    heat = cv2.cvtColor(cv2.applyColorMap(np.rint(cam * 255).astype(np.uint8), cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)
    return np.rint(.58 * rgb + .42 * heat).clip(0, 255).astype(np.uint8)

out=Path(__file__).parent
torch.set_num_threads(4)
base=ROOT/'results_alexandria_v1/context/alexandria/f1/s1'
cfg=config_for('alexandria')
ck=base/'best_model.pth'
rec=read_json(base/'completed.json')
track(ck,rec['artifacts']['best_model.pth'])
with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
 state=torch.load(ck,map_location='cpu',weights_only=True)
print(state['epoch'],flush=True)
model=MultiStreamWaveletNetContext(3,128,2,.2).eval()
model.load_state_dict(state['model_state_dict'])
conds=['reference','low','blur','low_light','severe']
m=read_json(ROOT/'cv_manifests_v1/alexandria/fold1.json')
for c in conds:
 t=pd.read_csv(base/f'assessment/predictions_{c}_r0.csv').set_index('file')
 if c=='reference':df=t[['group','y_true']].copy()
 df[c]=t.y_prob
df['mag']=[m['inventory'][x]['magnification'] for x in df.index]
assert set(df.index)==set(m['test'])
correct=df[(df.reference>=.5)==df.y_true]
correct=correct[(correct.low>=.5)==correct.y_true]
cases=[];rows=[]
for title,label,cond in [('Normal control',0,None),('OSCC retained',1,None),('Blur miss',1,'blur'),('Low-light miss',1,'low_light')]:
 sub=correct[(correct.y_true==label)&~correct.group.isin([z[1].group for z in cases])]
 sub=sub[(sub[cond]<.5)] if cond else sub[((sub[conds]>=.5)==label).all(axis=1)]
 print(title,len(sub),flush=True)
 if not len(sub):continue
 col=cond or 'low'
 key=(sub[col]-sub[col].median()).abs().idxmin()
 cases.append((key,sub.loc[key],title))
fig,axes=plt.subplots(len(cases),6,figsize=(14,2.68*len(cases)))
for i,(path,r,title) in enumerate(cases):
 print(path,flush=True)
 assert sha(Path(cfg.train_data_path)/path)==m['inventory'][path]['sha256']
 for j,c in enumerate(conds):
  x=input_view(cfg,path,int(r.y_true),c)
  cam,prob,a,g=attribution(model,x)
  diff=abs(prob-r[c])
  print(c,round(prob,5),round(r[c],5),diff,flush=True)
  assert (prob>=.5)==(r[c]>=.5) and cam.max()>0
  rgb=rgb_image(x)
  if j==0:
   axes[i,0].imshow(rgb); axes[i,0].set_xlabel(f'{title}  |  {int(r.mag)}×')
  ax=axes[i,j+1];ax.imshow(overlay(rgb,cam));ax.set_xlabel(f'P(OSCC) = {prob:.4f}',color='#a02a14' if (prob>=.5)!=r.y_true else '#173552')
  rows.append(dict(case=title,file=path,group=r.group,label=r.y_true,condition=c,saved=r[c],reproduced=prob,error=diff))
for ax in axes.flat:
 ax.set_xticks([]);ax.set_yticks([]);ax.set_frame_on(False)
for ax,txt in zip(axes[0],['Source field','Reference','Main degradation','Blur','Low light','Severe composite']):ax.set_title(txt,weight='bold',fontsize=11)
fig.subplots_adjust(left=.015,right=.985,top=.92,bottom=.095,wspace=.045,hspace=.22)
fig.suptitle('Alexandria   |   OSCC-targeted Grad-CAM++',fontsize=17,weight='bold',color='#173552')
cb=fig.colorbar(matplotlib.cm.ScalarMappable(cmap='jet'),cax=fig.add_axes([.31,.045,.38,.012]),orientation='horizontal',ticks=[0,1])
cb.set_label('Relative attribution within each map     •     Fold 1, seed 1, realisation 0')
write_csv(out/'heatmap_checks.csv',rows)
for name,dpi in [('Alexandria.png',300),('preview.png',87),('Alexandria.pdf',300)]:fig.savefig(out/name,dpi=dpi)
