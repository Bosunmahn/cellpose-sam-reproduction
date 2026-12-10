import numpy as np, cv2, glob, os
from scipy.ndimage import gaussian_filter
from PIL import Image
from cellpose import utils
def norm(a):
    a=a.astype(np.float32); out=np.zeros_like(a)
    for c in range(a.shape[-1]):
        x=a[...,c]
        if x.max()>0:
            lo,hi=np.percentile(x,1),np.percentile(x,99); out[...,c]=np.clip((x-lo)/(hi-lo+1e-6),0,None)
    return out
def rs(img,scale,interp=cv2.INTER_LINEAR):
    h,w=img.shape[:2]; return cv2.resize(img,(max(8,int(round(w*scale))),max(8,int(round(h*scale)))),interpolation=interp)
def load():
    out=[]
    for f in sorted(glob.glob('cptest/data/test/*_img.png')):
        img=norm(np.array(Image.open(f))); gt=np.array(Image.open(f.replace('_img','_masks'))).astype(np.int32)
        out.append((os.path.basename(f)[:3],img,gt,float(utils.diameters(gt)[0])))
    return out
def blur(img,s,axis=None):
    o=np.zeros_like(img)
    for c in range(img.shape[-1]): o[...,c]=gaussian_filter(img[...,c],sigma=s if axis is None else [s if a==axis else 0 for a in (0,1)])
    return o
def conditions(img,gt,diam,rng):
    """yield (name, image, gt, cyto3_diameter)"""
    yield 'clean',img,gt,diam
    for name,perm in (('chan_RGB',(0,1,2)),('chan_BRG',(2,0,1)),('chan_GBR',(1,2,0)),('chan_random',tuple(rng.permutation(3)))):
        yield name,img[...,list(perm)],gt,None
    for d in (10,15,30,60,90):
        sc=d/diam
        im2,g2=img,gt
        if max(img.shape[:2])*sc>1024:   # centre-crop before upscaling so the result is at most 1024 px
            h,w=img.shape[:2]; ch,cw=min(h,int(1024/sc)),min(w,int(1024/sc)); y0,x0=(h-ch)//2,(w-cw)//2; im2,g2=img[y0:y0+ch,x0:x0+cw],gt[y0:y0+ch,x0:x0+cw]
        yield f'size_{d}',rs(im2,sc),rs(g2.astype(np.float32),sc,cv2.INTER_NEAREST).astype(np.int32),30.0
    for lvl,k in zip(('low','medium','high'),(5,2.5,0.5)):
        yield f'noise_{lvl}',rng.poisson(np.clip(img,0,None)*k).astype(np.float32),gt,diam
    for lvl,s in zip(('low','medium','high'),(2,4,8)):
        yield f'blur_{lvl}',rng.poisson(np.clip(blur(img,s),0,None)*120).astype(np.float32),gt,diam
    sc=30.0/diam; i30=rs(img,sc); g30=rs(gt.astype(np.float32),sc,cv2.INTER_NEAREST).astype(np.int32); h,w=i30.shape[:2]
    for lvl,f in zip(('low','medium','high'),(2,5,10)):
        d=cv2.resize(blur(i30,f/2),(max(2,w//f),max(2,h//f)),interpolation=cv2.INTER_LINEAR); yield f'pixel_{lvl}',cv2.resize(d,(w,h),interpolation=cv2.INTER_LINEAR),g30,30.0
    for lvl,f in zip(('low','medium','high'),(2,6,12)):
        d=cv2.resize(blur(i30,f/2,axis=0),(w,max(2,h//f)),interpolation=cv2.INTER_LINEAR); yield f'aniso_{lvl}',cv2.resize(d,(w,h),interpolation=cv2.INTER_LINEAR),g30,30.0
