# Our version of Fig. 2d-e in the paper's layout (tall error-rate panel left, shorter AP panel top right). Run from cptest/.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Arial','font.size':17,'axes.spines.top':False,'axes.spines.right':False})
M=[('Cellpose (2021)','scores_aug.json','#808080'),('Cellpose3 cyto3','scores_cyto3.json','#d1423f'),('Cellpose-SAM','scores_sam.json','#257de0')]
M=[(n,json.load(open(f)),c) for n,f,c in M]
er=lambda r: np.array([(x['fp50']+x['fn50'])/(x['tp50']+x['fn50']) for x in r]); ap=lambda r: np.array([x['ap50'] for x in r])
fig=plt.figure(figsize=(11.4,9.85),dpi=200)
fig.text(0.065,0.955,'Performance on Cellpose test set',fontsize=20,style='italic',va='center')
fig.text(0.62,0.36,r'error rate $=\frac{FP+FN}{TP+FN}$',fontsize=20,va='center'); fig.text(0.62,0.25,'average\nprecision',fontsize=18,va='center'); fig.text(0.735,0.25,r'$=\frac{TP}{TP+FN+FP}$',fontsize=20,va='center')
for box,fn,yl,ylim,ticks,ref,lab in (([0.11,0.2,0.36,0.61],er,'error rate',(0,0.8),np.arange(0,0.81,0.1),{'Cellpose3 cyto3':0.292,'Cellpose-SAM':0.163},True),([0.66,0.49,0.31,0.32],ap,'average precision (AP) @ 0.5 IoU',(0.3,1.0),[0.4,0.6,0.8,1.0],{},False)):
    ax=fig.add_axes(box)
    for i,(n,r,c) in enumerate(M):
        v=fn(r); p=ax.violinplot([np.clip(v,*ylim)],positions=[i],widths=0.75,showextrema=False)
        for b in p['bodies']: b.set_facecolor(c); b.set_alpha(0.45); b.set_edgecolor('none')
        ax.plot([i-0.3,i+0.3],[v.mean()]*2,color=c,lw=4,solid_capstyle='butt'); ax.text(i,v.mean()+0.018*(ylim[1]-ylim[0]),'%.3f'%v.mean(),ha='center',va='bottom',fontsize=13 if lab else 11,fontweight='bold')
        if n in ref: ax.plot([i-0.42,i+0.42],[ref[n]]*2,color='black',lw=1.3,ls='--'); ax.text(i+0.44,ref[n]-0.004,'paper\n%.3f'%ref[n],fontsize=10,va='top',ha='center')
    ax.set_xticks(range(3)); ax.set_ylim(*ylim); ax.set_yticks(ticks); ax.set_xlim(-0.6,2.6); ax.set_ylabel(yl,fontsize=17 if lab else 15)
    if lab:
        ax.set_xticklabels([m[0] for m in M],rotation=45,ha='right',fontsize=17,fontweight='bold')
        for tl,m in zip(ax.get_xticklabels(),M): tl.set_color(m[2])
        ax.text(0.03,1.01,'n = 68 images',transform=ax.transAxes,fontsize=15)
    else: ax.set_xticklabels([])
fig.savefig('slides/img/ours_fig2de.png'); print('ok')
