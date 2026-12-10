import json, os, numpy as np, collections
from PIL import Image
from cellpose import models
idx=json.load(open('livecell/test_index.json')); m=models.CellposeModel(gpu=True); os.makedirs('livecell/strip',exist_ok=True)
for cell in ('Huh7','MCF7'):
    rs=[r for r in idx if r[0]==cell and os.path.exists('livecell/images/livecell_test_images/'+r[6])]
    g=collections.defaultdict(list)
    for r in rs: g[(r[1],r[2],r[4])].append(r)
    key=max(g,key=lambda k:len(g[k])); s=sorted(g[key],key=lambda r:r[3]); pick=[s[int(round(i*(len(s)-1)/3))] for i in range(4)]
    for r in pick:
        img=np.array(Image.open('livecell/images/livecell_test_images/'+r[6])); mk=m.eval(img)[0]
        np.savez_compressed(f'livecell/strip/{cell}_{int(r[3]):03d}.npz',img=img,mask=mk.astype(np.uint16)); print(cell,r[3],r[6],r[5],int(mk.max()),flush=True)
