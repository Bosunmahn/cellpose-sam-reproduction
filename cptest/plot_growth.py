# Figure B: growth curves from Cellpose-SAM counts vs human counts (LiveCell test images). Run from cptest/.
import json, collections, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
BL,HU='#257de0','#222222'
d=json.load(open('livecell/counts_all.json')); by=collections.defaultdict(list)
for r in d.values(): by[r['cell']].append(r)
cells=sorted(by); out={'n_images':len(d)}
fig=plt.figure(figsize=(14,5.3),dpi=220)
gl=fig.add_gridspec(2,4,left=0.05,right=0.635,top=0.9,bottom=0.11,wspace=0.32,hspace=0.42)
rates={}
for i,c in enumerate(cells):
    rs=by[c]; hs=sorted(set(r['hour'] for r in rs)); ax=fig.add_subplot(gl[i//4,i%4]); fit={}
    for key,col,lab in (('gt',HU,'human'),('pred',BL,'Cellpose-SAM')):
        m=np.array([np.mean([r[key] for r in rs if r['hour']==h]) for h in hs]); t=np.array(hs,float)
        k,b=np.polyfit(t/24,np.log(np.maximum(m,1)),1); fit[key]=k   # growth rate per day from a straight line on log counts
        ax.plot(t,m,'o',ms=3.2,color=col,alpha=0.85); ax.plot(t,np.exp(b+k*t/24),'-',lw=1.6,color=col)
    rates[c]=fit; g=sum(r['gt'] for r in rs); p=sum(r['pred'] for r in rs)
    out[c]=dict(n=len(rs),hours=[hs[0],hs[-1]],count_ratio=round(p/g,3),rate_human=round(fit['gt'],3),rate_model=round(fit['pred'],3),
                doubling_h_human=round(24*np.log(2)/fit['gt'],1),doubling_h_model=round(24*np.log(2)/fit['pred'],1))
    ax.set_yscale('log'); ax.set_title(c,fontsize=13,fontweight='bold',loc='left',pad=3); ax.set_xticks([0,24,48,72,96,120][:int(hs[-1]//24)+1]); ax.tick_params(labelsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:'%g'%v)); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lo,hi=ax.get_ylim();
    if hi/lo<4: ax.set_ylim(lo/1.6,hi*1.6)
    if i==0: ax.text(0.97,0.20,'human',color=HU,transform=ax.transAxes,ha='right',fontsize=11); ax.text(0.97,0.06,'Cellpose-SAM',color=BL,transform=ax.transAxes,ha='right',fontsize=11)
    if i>=4: ax.set_xlabel('hours')
    if i%4==0: ax.set_ylabel('cells per image')
# right: growth rate per cell line, human vs model, as paired bars
order=sorted(cells,key=lambda c:-rates[c]['gt']); x=np.array([rates[c]['gt'] for c in cells]); y=np.array([rates[c]['pred'] for c in cells])
ax=fig.add_axes([0.71,0.2,0.275,0.66]); xs=np.arange(len(order)); w=0.38
ax.bar(xs-w/2,[rates[c]['gt'] for c in order],w,color=HU,label='human'); ax.bar(xs+w/2,[rates[c]['pred'] for c in order],w,color=BL,label='Cellpose-SAM')
ax.set_xticks(xs); ax.set_xticklabels(order,rotation=45,ha='right',fontsize=11); ax.set_ylabel('growth rate (per day)'); ax.set_ylim(0,1.2); ax.legend(frameon=False,fontsize=11,loc='upper right')
out['rate_r']=round(float(np.corrcoef(x,y)[0,1]),3); out['rate_mean_abs_diff']=round(float(np.mean(np.abs(x-y))),3)
fig.savefig('slides/img/ours_growth.png'); plt.close(); json.dump(out,open('livecell/growth_summary.json','w'),indent=1); print(json.dumps(out,indent=1))
