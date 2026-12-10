# Our version of Fig. 2g, laid out to the same proportions as the paper's panel. Run from cptest/.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from skimage.segmentation import find_boundaries
from scipy.ndimage import binary_dilation
plt.rcParams.update({'font.family':'Arial'})
BL='#257de0'; picks=['022','018','017','015','030','024','037','047']; apd={x['img']:x['ap50'] for x in json.load(open('scores_sam.json'))}
fig=plt.figure(figsize=(10.8,5.85),dpi=200); W,H=1080,585; xs=[25,293,562,831]; ys=[65,340]; T=225
fig.text(25/W,1-30/H,'Example segmentations from Cellpose test set',fontsize=21,style='italic',va='center',ha='left')
fig.text(1055/W,1-44/H,'Cellpose-SAM',fontsize=17,fontweight='bold',color=BL,va='center',ha='right')
for n,k in enumerate(picks):
    im=np.array(Image.open(f'data/test/{k}_img.png')).astype(float); pr=np.array(Image.open(f'pred_sam/{k}_pred.png'))
    g0=im[...,1]; keep_c=np.where(g0.max(0)>=5)[0]; keep_r=np.where(g0.max(1)>=5)[0]      # drop blank black bands
    im=im[keep_r.min():keep_r.max()+1,keep_c.min():keep_c.max()+1]; pr=pr[keep_r.min():keep_r.max()+1,keep_c.min():keep_c.max()+1]
    nrm=lambda a:(np.clip((a-np.percentile(a,1))/(np.percentile(a,99.5)-np.percentile(a,1)+1e-6),0,1))
    g=nrm(im[...,1]); rgb=np.stack([np.zeros_like(g),g,nrm(im[...,0])],-1) if im[...,0].max()>0 else np.stack([g,g,g],-1)
    s=int(min(rgb.shape[:2])*0.8); y0=(rgb.shape[0]-s)//2; x0=(rgb.shape[1]-s)//2; rgb=rgb[y0:y0+s,x0:x0+s]; pr=pr[y0:y0+s,x0:x0+s]
    b=find_boundaries(pr,mode='inner'); b=binary_dilation(b,iterations=1) if s>260 else b; rgb[b]=(0.25,0.6,1.0)
    x=xs[n%4]; y=ys[n//4]; ax=fig.add_axes([x/W,1-(y+T)/H,T/W,T/H]); ax.imshow(rgb); ax.axis('off')
    fig.text((x+T)/W,1-(y+T+13)/H,'AP@0.5=%.2f'%apd[k],fontsize=18,color=BL,ha='right',va='center')
fig.savefig('slides/img/ours_fig2g.png'); print('ok')
