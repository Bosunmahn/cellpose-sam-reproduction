import sys, json, time, os, numpy as np
sys.path.insert(0,'cptest/fig3'); from degrade import load, conditions
from cellpose import models, metrics
from importlib.metadata import version
which=sys.argv[1]; V=version('cellpose'); print(which,V,flush=True)
out=f'cptest/fig3/results_{which}.json'; res=json.load(open(out)) if os.path.exists(out) else {}
if which=='sam': m=models.CellposeModel(gpu=True)
else: m=models.CellposeModel(gpu=False,model_type='cyto3')
data=load(); t0=time.time()
EX={'017'}; os.makedirs('cptest/fig3/examples',exist_ok=True)
for k,img,gt,diam in data:
    if k in res: continue
    rng=np.random.default_rng(int(k)); r={}
    for name,im,g,cd in conditions(img,gt,diam,rng):
        if which=='sam': pr=m.eval(im)[0]
        else:
            if name.startswith('chan_') : continue
            pr=m.eval(im,channels=[2,1],diameter=cd)[0]
        ap,tp,fp,fn=metrics.average_precision([g],[pr.astype(np.int32)],threshold=[0.5]); r[name]=dict(ap=float(ap[0,0]),tp=int(tp[0,0]),fp=int(fp[0,0]),fn=int(fn[0,0]))
        if k in EX: np.savez_compressed(f'cptest/fig3/examples/{which}_{k}_{name}.npz',img=im.astype(np.float16),pred=pr.astype(np.uint16),gt=g.astype(np.uint16))
    res[k]=r; json.dump(res,open(out,'w')); print(k,'clean %.2f'%r['clean']['ap'],round(time.time()-t0),'s',flush=True)
names=list(next(iter(res.values())).keys())
for n in names: print('%-14s AP %.3f'%(n,np.mean([res[k][n]['ap'] for k in res])))
print('DONE')
