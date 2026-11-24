"""Source-level acquisition and image bags. Never assigns labels to patches."""
import cv2
import numpy as np
import torch
import albumentations as A
from detail_protocol import SOURCE_LIMIT, PATCH_WINDOW, PATCH_STRIDE, PATCH_COUNT, TISSUE_MIN


def starts(length):
    return sorted(set(range(0, max(0,length-PATCH_WINDOW)+1, PATCH_STRIDE)) | {max(0,length-PATCH_WINDOW)})


def patch_boxes(mask, rng=None):
    """Four spatially distributed windows, chosen without labels or predictions."""
    h,w=mask.shape
    if min(h,w)<PATCH_WINDOW:
        raise ValueError('Pad the source before selecting patches')
    integral=cv2.integral((mask>0).astype('uint8'))
    candidates=[]
    for y in starts(h):
        for x in starts(w):
            x2,y2=x+PATCH_WINDOW,y+PATCH_WINDOW
            coverage=(integral[y2,x2]-integral[y,x2]-integral[y2,x]+integral[y,x])/(PATCH_WINDOW**2)
            candidates.append((x,y,x2,y2,float(coverage)))
    selected=[]
    for row,col in ((0,0),(0,1),(1,0),(1,1)):
        pool=[b for b in candidates if int((b[0]+b[2])/2>=w/2)==col and int((b[1]+b[3])/2>=h/2)==row]
        if not pool:
            pool=candidates  # Very small images may have fewer than four distinct windows.
        eligible=[b for b in pool if b[4]>=TISSUE_MIN]
        if not eligible:
            best=max(b[4] for b in pool)
            eligible=[b for b in pool if b[4]==best]
        if rng is not None:
            chosen=eligible[int(rng.integers(len(eligible)))]
        else:
            cx,cy=(col+.5)*w/2,(row+.5)*h/2
            chosen=min(eligible,key=lambda b:(((b[0]+b[2])/2-cx)**2+((b[1]+b[3])/2-cy)**2,b[1],b[0]))
        selected.append(chosen)
    return selected


def acquisition(quality, degradation=None, stress_ops=None):
    if degradation:
        return A.Compose(stress_ops or [], seed=2026)
    if quality=='low':
        return A.Compose([
            A.ImageCompression(quality_range=(45,85),p=1),
            A.GaussianBlur(blur_limit=(5,9),p=.5),
            A.GaussNoise(std_range=(.01,.04),p=.5),
            A.RandomBrightnessContrast(brightness_limit=.12,contrast_limit=.12,p=.5),
            A.HueSaturationValue(hue_shift_limit=5,sat_shift_limit=8,val_shift_limit=5,p=.5),
        ],seed=2026)
    return A.Compose([],seed=2026)


class DetailTransform:
    def __init__(self, config, quality, training=False, degradation=None, stress_ops=None):
        self.include_patches=config.experiment_id=='DETAIL'
        self.training=training
        self.acquisition=acquisition(quality,degradation,stress_ops)
        self.set_random_seed(config.seed if training else config.quality_eval_seed)

    def set_random_seed(self,seed):
        self.geometry_rng=np.random.default_rng(seed)
        self.patch_rng=np.random.default_rng((seed+71)%(2**32))
        self.acquisition.set_random_seed(seed)

    def prepare(self,image,mask):
        h,w=image.shape[:2]
        if max(h,w)>SOURCE_LIMIT:
            factor=SOURCE_LIMIT/max(h,w)
            shape=(round(w*factor),round(h*factor))
            image=cv2.resize(image,shape,interpolation=cv2.INTER_AREA)
            mask=cv2.resize(mask,shape,interpolation=cv2.INTER_NEAREST)
        if self.training:
            if self.geometry_rng.random()<.5:
                image,mask=image[:,::-1],mask[:,::-1]
            if self.geometry_rng.random()<.5:
                image,mask=image[::-1],mask[::-1]
            k=int(self.geometry_rng.integers(4))
            image,mask=np.rot90(image,k),np.rot90(mask,k)
        image,mask=np.ascontiguousarray(image),np.ascontiguousarray(mask)
        # Only the source acquisition is degraded; white padding is added later.
        acquired=self.acquisition(image=image)['image']
        h,w=image.shape[:2]
        bottom,right=max(0,PATCH_WINDOW-h),max(0,PATCH_WINDOW-w)
        mask=cv2.copyMakeBorder(mask,0,bottom,0,right,cv2.BORDER_CONSTANT,value=0)
        acquired=cv2.copyMakeBorder(acquired,0,bottom,0,right,cv2.BORDER_CONSTANT,value=(255,255,255))
        return acquired,mask

    def render_views(self,image,mask):
        acquired,selection_mask=self.prepare(image,mask)
        global_view=cv2.resize(acquired,(256,256),interpolation=cv2.INTER_AREA)
        boxes=patch_boxes(selection_mask,self.patch_rng if self.training else None) if self.include_patches else []
        views=[global_view]+[cv2.resize(acquired[y:y2,x:x2],(256,256),interpolation=cv2.INTER_AREA)
                             for x,y,x2,y2,_ in boxes]
        return views,boxes

    def __call__(self,*,image,mask):
        views,_=self.render_views(image,mask)
        array=np.stack(views).transpose(0,3,1,2).astype('float32')/127.5-1
        return {'image':torch.from_numpy(np.ascontiguousarray(array))}
