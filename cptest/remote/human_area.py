import json, collections, numpy as np
d=json.load(open('livecell/livecell_coco_test.json'))
ims=d['images']; ims=list(ims.values()) if isinstance(ims,dict) else ims
an=d['annotations']; an=list(an.values()) if isinstance(an,dict) else an
A=collections.defaultdict(list)
for a in an: A[a['image_id']].append(a['area'])
out={}
for im in ims:
    ar=np.array(A.get(im['id'],[0.0])); out[im['file_name']]=dict(n=len(ar),med_area=float(np.median(ar)),cov=float(ar.sum()/(im['width']*im['height'])))
json.dump(out,open('livecell/human_area.json','w')); print(len(out), list(out.items())[:2])
