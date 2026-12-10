# Figure C: cell size over time, human vs Cellpose-SAM, same style as the growth curves. Run from cptest/.
import json, glob, collections, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
BL,HU='#257de0','#222222'
d=json.load(open('livecell/counts_all.json')); H=json.load(open('livecell/human_area.json')); by=collections.defaultdict(list)
for f,r in d.items(): r['h_area']=H[f]['med_area']; by[r['cell']].append(r)
fig=plt.figure(figsize=(14,5.3),dpi=220)
gl=fig.add_gridspec(2,4,left=0.05,right=0.6,top=0.9,bottom=0.11,wspace=0.42,hspace=0.42)
for i,c in enumerate(sorted(by)):
    rs=by[c]; hs=sorted(set(r['hour'] for r in rs)); ax=fig.add_subplot(gl[i//4,i%4])
    for key,col in (('h_area',HU),('med_area',BL)):
        ax.plot(hs,[np.mean([r[key] for r in rs if r['hour']==h]) for h in hs],'-o',ms=3,lw=1.6,color=col)
    ax.set_ylim(0,ax.get_ylim()[1]*1.08); ax.set_title(c,fontsize=13,fontweight='bold',loc='left',pad=3); ax.set_xticks([0,24,48,72,96,120][:int(hs[-1]//24)+1]); ax.tick_params(labelsize=10)
    if i==0: ax.text(0.97,0.20,'human',color=HU,transform=ax.transAxes,ha='right',fontsize=11); ax.text(0.97,0.06,'Cellpose-SAM',color=BL,transform=ax.transAxes,ha='right',fontsize=11)
    if i>=4: ax.set_xlabel('hours')
    if i%4==0: ax.set_ylabel('cell size (pixels)')
for row,cell in enumerate(('Huh7','MCF7')):
    fs=sorted(glob.glob(f'livecell/strip/{cell}_*.npz')); fs=[fs[0],fs[1],fs[3]]
    for j,f in enumerate(fs):
        z=np.load(f); im=z['img'].astype(float); mk=z['mask']; s=260; y0=(im.shape[0]-s)//2; x0=(im.shape[1]-s)//2; im=im[y0:y0+s,x0:x0+s]; mk=mk[y0:y0+s,x0:x0+s]
        g=np.clip((im-np.percentile(im,1))/(np.percentile(im,99)-np.percentile(im,1)),0,1); rgb=np.stack([g,g,g],-1); rgb[find_boundaries(mk,mode='inner')]=(0.15,0.49,0.88)
        ax=fig.add_axes([0.665+j*0.111,0.52-row*0.45,0.107,0.107*14/5.3]); ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title('%d h'%int(f[-7:-4]),fontsize=12,pad=3)
        if j==0: ax.set_ylabel(cell,fontsize=14,fontweight='bold',labelpad=6)
fig.savefig('slides/img/ours_size.png'); print('ok')
