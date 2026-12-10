# Noise x blur: the 4x4 example grid with the mean score under every tile, and one plot beside it. Run from cptest/fig3.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
plt.rcParams.update({'font.family':'Arial','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
S=[0,2,4,8]; K=[120,5,2.5,0.5]; LV=['none','low','medium','high']; BL,RD='#257de0','#d1423f'
def load(fs):
    d={}
    for f in fs: d.update(json.load(open(f)))
    return d
R={'Cellpose-SAM':load(['grid_sam_0.json','grid_sam_1.json']),'cyto3':load(['grid_cyto3_-1.json'])}
ms=lambda d,s,k: (np.mean([d[i][f'{s}_{k}'] for i in d]), np.std([d[i][f'{s}_{k}'] for i in d])/np.sqrt(len(d)))
def ex(s,k):
    z=np.load(f'grid_examples/017_{s}_{k}.npz'); im=z['img'].astype(np.float32); o=np.zeros(im.shape[:2]+(3,),np.float32)
    nr=lambda x: np.clip((x-np.percentile(x,1))/(np.percentile(x,99.5)-np.percentile(x,1)+1e-6),0,1) if x.max()>0 else x
    o[...,1]=nr(im[...,1]); o[...,2]=nr(im[...,0]); o[find_boundaries(z['pred'],mode='inner')]=(1,0.9,0.2)
    h,w=o.shape[:2]; c=int(min(h,w)*0.5); cw=int(c*1.26); y0,x0=(h-c)//2,(w-cw)//2; return o[y0:y0+c,x0:x0+cw]
fig=plt.figure(figsize=(14,6.0),dpi=220); T=0.088; TH=0.07*14/6.0
for i,s in enumerate(S):
    for j,k in enumerate(K):
        ax=fig.add_axes([0.065+j*(T+0.006),0.72-i*(TH+0.05),T,TH]); ax.imshow(ex(s,k)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        m=ms(R['Cellpose-SAM'],s,k)[0]; ax.set_xlabel('AP = %.2f'%m,fontsize=12,labelpad=2,color=BL,fontweight='bold' if m>=0.5 else 'normal')
        if i==0: ax.set_title(LV[j],fontsize=12,pad=4)
        if j==0: ax.set_ylabel(LV[i],fontsize=12,labelpad=4)
fig.text(0.065+2*(T+0.006)-0.003,0.975,'noise',ha='center',va='center',fontsize=14,fontweight='bold'); fig.text(0.02,0.5,'blur',va='center',rotation=90,fontsize=14,fontweight='bold')
# right: paired bars, noise and blur raised together (the diagonal of the grid)
ax=fig.add_axes([0.57,0.2,0.4,0.62]); diag=list(zip(S,K)); xs=np.arange(4); w=0.38
for n,c,dx in (('Cellpose-SAM',BL,-w/2),('cyto3',RD,w/2)):
    v=[ms(R[n],s,k) for s,k in diag]; ax.bar(xs+dx,[a[0] for a in v],w,yerr=[a[1] for a in v],color=c,label=n,error_kw=dict(lw=1.2,capsize=3,ecolor='#333333'))
    for x,a in zip(xs+dx,v): ax.text(x,a[0]+a[1]+0.02,'%.2f'%a[0],ha='center',va='bottom',fontsize=12)
ax.set_ylim(0,1); ax.set_yticks([0,0.5,1.0]); ax.set_xticks(xs); ax.set_xticklabels(LV); ax.legend(frameon=False,fontsize=13,loc='upper right')
ax.set_xlabel('noise and blur together',fontsize=14); ax.set_ylabel('AP @ 0.5 IoU',fontsize=14)
fig.savefig('../slides/img/ours_grid.png'); print('ok')
