import json, os, sys, time, random, numpy as np
from PIL import Image
from cellpose import models
part=int(sys.argv[1]); nparts=int(sys.argv[2])
idx=sorted(json.load(open('livecell/test_index.json')),key=lambda r:r[6]); random.Random(0).shuffle(idx)
done={}
for f in ('livecell/counts_0.json','livecell/counts_1.json','livecell/counts_all.json'):
    if os.path.exists(f): done.update(json.load(open(f)))
idx=[r for r in idx if r[6] not in done and os.path.exists('livecell/images/livecell_test_images/'+r[6])]
idx=[r for i,r in enumerate(idx) if i%nparts==part]
out='livecell/counts_all.json' if nparts==1 else f'livecell/counts_p{part}.json'; res=dict(done) if nparts==1 else {}
m=models.CellposeModel(gpu=True); t0=time.time()
for n,r in enumerate(idx):
    fn=r[6]
    img=np.array(Image.open('livecell/images/livecell_test_images/'+fn)); masks=m.eval(img)[0]
    areas=np.bincount(masks.ravel())[1:]; res[fn]=dict(cell=r[0],well=r[1],pos=r[2],hour=r[3],crop=r[4],gt=r[5],pred=int(masks.max()),cov=float((masks>0).mean()),med_area=float(np.median(areas)) if len(areas) else 0)
    if n%10==0: json.dump(res,open(out,'w')); print(n,len(idx),fn,r[5],int(masks.max()),round(time.time()-t0),'s',flush=True)
json.dump(res,open(out,'w')); print('DONE')
