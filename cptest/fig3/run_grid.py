import sys, json, time, os, numpy as np
sys.path.insert(0,'cptest/fig3'); from degrade import load, blur
from cellpose import models, metrics
which=sys.argv[1]; part=int(sys.argv[2]) if len(sys.argv)>2 else -1; nparts=int(sys.argv[3]) if len(sys.argv)>3 else 1
out=f'cptest/fig3/grid_{which}_{part}.json'; res=json.load(open(out)) if os.path.exists(out) else {}
m=models.CellposeModel(gpu=True) if which=='sam' else models.CellposeModel(gpu=False,model_type='cyto3')
SIG=[0,2,4,8]; K=[120,5,2.5,0.5]   # blur sigma (px); Poisson scale (120 = near noise-free, as in the paper's blur test)
data=[d for i,d in enumerate(load()) if part<0 or i%nparts==part]; t0=time.time(); os.makedirs('cptest/fig3/grid_examples',exist_ok=True)
for k,img,gt,diam in data:
    if k in res: continue
    rng=np.random.default_rng(1000+int(k)); r={}
    for s in SIG:
        b=blur(img,s) if s>0 else img
        for kk in K:
            im=rng.poisson(np.clip(b,0,None)*kk).astype(np.float32)
            pr=m.eval(im)[0] if which=='sam' else m.eval(im,channels=[2,1],diameter=diam)[0]
            ap,tp,fp,fn=metrics.average_precision([gt],[pr.astype(np.int32)],threshold=[0.5]); r[f'{s}_{kk}']=float(ap[0,0])
            if k=='017' and which=='sam': np.savez_compressed(f'cptest/fig3/grid_examples/017_{s}_{kk}.npz',img=im.astype(np.float16),pred=pr.astype(np.uint16))
    res[k]=r; json.dump(res,open(out,'w')); print(k,round(time.time()-t0),'s',flush=True)
print('DONE')
