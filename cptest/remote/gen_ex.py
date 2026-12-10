import sys, os, numpy as np
sys.path.insert(0,'cptest/fig3'); from degrade import load, conditions
from cellpose import models
keys=set(sys.argv[1:]); m=models.CellposeModel(gpu=True)
for k,img,gt,diam in load():
    if k not in keys: continue
    rng=np.random.default_rng(int(k))
    for name,im,g,cd in conditions(img,gt,diam,rng):
        pr=m.eval(im)[0]
        np.savez_compressed(f'cptest/fig3/examples/sam_{k}_{name}.npz',img=im.astype(np.float16),pred=pr.astype(np.uint16),gt=g.astype(np.uint16)); print(k,name,flush=True)
print('DONE')
