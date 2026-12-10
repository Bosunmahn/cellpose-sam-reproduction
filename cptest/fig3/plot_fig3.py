import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Arial','font.size':14,'axes.spines.top':False,'axes.spines.right':False})
S=json.load(open('cptest/fig3/results_sam.json')); C=json.load(open('cptest/fig3/results_cyto3.json')); keys=sorted(S.keys()); n=len(keys)
PU,GR='#257de0','#d1423f'  # our colours: deliberately different from the paper's purple/green
EXK='011'   # example image shown in the tiles
def ms(R,name,ks): v=np.array([R[k][name]['ap'] for k in ks if name in R[k]]); return v.mean(), v.std()/np.sqrt(len(v)), v
def ex(name):
    d=np.load(f'cptest/fig3/examples/sam_{EXK}_{name}.npz'); im=d['img'].astype(np.float32); o=np.zeros(im.shape[:2]+(3,),np.float32)
    def nr(x): return np.clip((x-np.percentile(x,1))/(np.percentile(x,99.5)-np.percentile(x,1)+1e-6),0,1) if x.max()>0 else x
    if name.startswith('chan_'): 
        for c in range(3): o[...,c]=nr(im[...,c])
    else: o[...,1]=nr(im[...,1]); o[...,2]=nr(im[...,0])
    if name.startswith('pixel_'):   # display only: draw the coarse pixels (before interpolation back), as the paper's tiles do
        k={'low':2,'medium':5,'high':10}[name[6:]]; h,w=(o.shape[0]//k)*k,(o.shape[1]//k)*k
        o=np.kron(o[:h,:w].reshape(h//k,k,w//k,k,3).mean((1,3)),np.ones((k,k,1),np.float32))
    return o
from skimage.segmentation import find_boundaries
def draw(ax,name,win):
    """image tile with thin vector outlines: human-drawn (yellow, solid) and Cellpose-SAM (blue, dashed)"""
    o=ex(name); d=np.load(f'cptest/fig3/examples/sam_{EXK}_{name}.npz'); h,w=o.shape[:2]; s=min(win,h,w); y0,x0=origin(h,w,s)
    ax.imshow(o[y0:y0+s,x0:x0+s],interpolation='nearest'); lw=1.5
    for key,col,ls in (('gt','#ffe033','-'),('pred','#4da3ff',(0,(3,2)))):
        m=d[key][y0:y0+s,x0:x0+s]
        for l in np.unique(m)[1:]:
            ax.contour(np.pad(m==l,1)[1:-1,1:-1] if False else (m==l).astype(float),levels=[0.5],colors=[col],linewidths=lw,linestyles=[ls])
    ax.set_xlim(-0.5,s-0.5); ax.set_ylim(s-0.5,-0.5); ax.axis('off')
def crop(o,frac=0.35):
    h,w=o.shape[:2]; s=int(min(h,w)*frac); y0,x0=origin(h,w,s); return o[y0:y0+s,x0:x0+s]
CW,SW=150,110
_g=np.load(f'cptest/fig3/examples/sam_{EXK}_clean.npz')['gt']>0; _H,_W=_g.shape; _c=np.cumsum(np.cumsum(np.pad(_g,((1,0),(1,0))),0),1)
_best=max(((_c[y+CW,x+CW]-_c[y,x+CW]-_c[y+CW,x]+_c[y,x]),y,x) for y in range(0,_H-CW,4) for x in range(0,_W-CW,4)); CEN=((_best[1]+CW/2)/_H,(_best[2]+CW/2)/_W)
def origin(h,w,s): return int(np.clip(CEN[0]*h-s/2,0,h-s)), int(np.clip(CEN[1]*w-s/2,0,w-s))
panels={'c':('robustness to Poisson noise','noise',['low','medium','high']),'d':('robustness to pixel size','pixel',['low','medium','high']),'e':('robustness to blur','blur',['low','medium','high']),'f':('robustness to anisotropic blur','aniso',['low','medium','high'])}
out={}
# layout copied from the paper's panels: three square tiles on the left (each 19% of the width), plot on the right
TA=lambda fig,i: fig.add_axes([0.012+i*0.2,0.2,0.19,0.19*8.6/2.9])
PA=lambda fig: fig.add_axes([0.72,0.27,0.265,0.5])
for p,(title,key,lv) in panels.items():
    fig=plt.figure(figsize=(8.6,2.9),dpi=220); gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,0.5,1.9])
    for i,l in enumerate(lv):
        ax=TA(fig,i); ax.imshow(crop(ex(f'{key}_{l}'),{'noise':0.6,'blur':0.6,'pixel':0.5}.get(key,0.5)),interpolation='nearest'); ax.axis('off'); ax.set_title(l,y=-0.22,fontsize=14)
    ax=PA(fig)
    for R,c,lab in ((S,PU,'Cellpose-SAM'),(C,GR,'cyto3')):
        m=[ms(R,f'{key}_{l}',keys) for l in lv]; ax.errorbar(range(3),[a[0] for a in m],yerr=[a[1] for a in m],color=c,lw=2,capsize=2); ax.text(0.04,0.93 if c==PU else 0.06,lab,color=c,fontsize=13,transform=ax.transAxes,va='center'); out[f'{p}_{lab}']=[round(a[0],3) for a in m]
    ax.set_ylim(0,1); ax.set_xticks(range(3)); ax.set_xticklabels(lv); ax.set_xlim(-0.15,2.15); ax.set_yticks([0,0.5,1.0]); ax.set_ylabel('AP @ 0.5 IoU'); ax.set_xlabel({'noise':'noise','pixel':'pixel size','blur':'blur','aniso':'anisotropic blur'}[key])
    fig.suptitle(title,x=0.01,ha='left',fontsize=17,style='italic'); fig.subplots_adjust(left=0.01,right=0.99,top=0.86,bottom=0.2,wspace=0.06); fig.savefig(f'cptest/slides/img/ours_fig3{p}.png'); plt.close()
# a: channel order. Labels follow the paper's convention (the letters say which colour each original channel is shown as),
# which is the reverse of how degrade.py named the two cyclic shifts, so those two are swapped here.
PM={'RGB':'RGB','BRG':'GBR','GBR':'BRG','random':'random'}
fig=plt.figure(figsize=(8.6,2.9),dpi=220); gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,0.5,1.9])
for i,l in enumerate(['RGB','BRG','GBR']):
    ax=TA(fig,i); draw(ax,f'chan_{PM[l]}',CW); ax.set_title(l,y=-0.22,fontsize=14)
ax=PA(fig); names=['RGB','BRG','GBR','random']; vals=[ms(S,f'chan_{PM[l]}',keys) for l in names]
pv=ax.violinplot([v[2] for v in vals],positions=range(4),widths=0.7,showextrema=False)
for b in pv['bodies']: b.set_facecolor(PU); b.set_alpha(0.45)
for i,v in enumerate(vals): ax.plot([i-0.3,i+0.3],[v[0]]*2,color=PU,lw=2.5); ax.text(i,v[0]+0.02,'%.2f'%v[0],ha='center',fontsize=10)
out['a_Cellpose-SAM']=[round(v[0],3) for v in vals]
ax.set_ylim(0,1); ax.set_xticks(range(4)); ax.set_xticklabels(['RGB','BRG','GBR','Random'],rotation=25); ax.set_yticks([0,0.25,0.5,0.75,1.0]); ax.set_ylabel('AP @ 0.5 IoU'); ax.text(1.2,0.3,'Cellpose-SAM',color=PU)
fig.text(0.607,0.80,'Cellpose-SAM',color=PU,fontsize=13,fontweight='bold',ha='right'); fig.text(0.425,0.80,'ground-truth',color='#c9a800',fontsize=13,fontweight='bold',ha='right')
from matplotlib.lines import Line2D
fig.add_artist(Line2D([0.437,0.462],[0.822,0.822],color='#4da3ff',lw=2,ls=(0,(3,2)),transform=fig.transFigure)); fig.add_artist(Line2D([0.262,0.287],[0.822,0.822],color='#ffe033',lw=2,transform=fig.transFigure)); fig.suptitle('invariance to channel order',x=0.01,ha='left',fontsize=17,style='italic'); fig.subplots_adjust(left=0.01,right=0.99,top=0.86,bottom=0.22,wspace=0.06); fig.savefig('cptest/slides/img/ours_fig3a.png'); plt.close()
# b: size
fig=plt.figure(figsize=(8.6,2.9),dpi=220); gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,0.5,1.9]); D=[10,15,30,60,90]
for i,d in enumerate([10,30,90]):
    ax=TA(fig,i); draw(ax,f'size_{d}',SW); ax.set_title(('cell diameter=%dpx' if i==0 else '%dpx')%d,y=-0.22,fontsize=13)
ax=PA(fig)
for R,c,lab in ((S,PU,'Cellpose-SAM'),(C,GR,'cyto3')):
    m=[ms(R,f'size_{d}',keys) for d in D]; ax.errorbar(range(5),[a[0] for a in m],yerr=[a[1] for a in m],color=c,lw=2,capsize=2); out[f'b_{lab}']=[round(a[0],3) for a in m]
ax.text(0.04,0.93,'Cellpose-SAM',color=PU,transform=ax.transAxes,va='center'); ax.text(0.62,0.12,'cyto3',color=GR,transform=ax.transAxes)
ax.set_ylim(0,1); ax.set_xticks(range(5)); ax.set_xticklabels(D); ax.set_yticks([0,0.5,1.0]); ax.set_ylabel('AP @ 0.5 IoU'); ax.set_xlabel('cell diameter (pixels)')
fig.suptitle('mostly invariant to size',x=0.01,ha='left',fontsize=17,style='italic'); fig.subplots_adjust(left=0.01,right=0.99,top=0.86,bottom=0.2,wspace=0.06); fig.savefig('cptest/slides/img/ours_fig3b.png'); plt.close()
print('n images',n); print(json.dumps(out,indent=0)); json.dump(dict(n=n,**out),open('cptest/fig3/summary.json','w'))
