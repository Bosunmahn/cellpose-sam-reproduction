import glob, os, time, json, numpy as np
from PIL import Image
from cellpose import models, metrics
fs=sorted(glob.glob('cptest/data/test/*_img.png')); os.makedirs('cptest/pred_aug',exist_ok=True)
m=models.Cellpose(gpu=False, model_type='cyto')
gts,prs,rows=[],[],[]; t0=time.time()
for f in fs:
    k=os.path.basename(f)[:3]; img=np.array(Image.open(f)); gt=np.array(Image.open(f.replace('_img','_masks'))).astype(np.int32)
    out=f'cptest/pred_aug/{k}_pred.png'
    if os.path.exists(out): pr=np.array(Image.open(out)).astype(np.int32); d=None
    else:
        pr,flows,styles,d=m.eval(img,diameter=None,channels=[2,1],augment=True); pr=pr.astype(np.int32); Image.fromarray(pr.astype(np.uint16)).save(out)
    gts.append(gt); prs.append(pr)
ap,tp,fp,fn=metrics.average_precision(gts,prs,threshold=[0.5,0.75,0.9])
for i,f in enumerate(fs): rows.append(dict(img=os.path.basename(f)[:3],gt=int(gts[i].max()),pred=int(prs[i].max()),ap50=float(ap[i,0]),ap75=float(ap[i,1]),ap90=float(ap[i,2]),tp50=int(tp[i,0]),fp50=int(fp[i,0]),fn50=int(fn[i,0])))
json.dump(rows,open('cptest/scores_aug.json','w'),indent=1)
print('time',round(time.time()-t0),'s'); a=np.array(ap)
print('ALL  n=%d  AP@0.5 %.3f  @0.75 %.3f  @0.9 %.3f'%(len(fs),*a.mean(0)))
print('first 11 (specialised?)  AP@0.5 %.3f  @0.75 %.3f  @0.9 %.3f'%tuple(a[:11].mean(0)))
print('rest 57 (generalised?)   AP@0.5 %.3f  @0.75 %.3f  @0.9 %.3f'%tuple(a[11:].mean(0)))
for r in rows:
    if r['gt'] in (521,) or r['tp50']==485: print('candidate Fig3 image',r)
print([ (r['img'],r['gt']) for r in rows if 480<r['gt']<560])
