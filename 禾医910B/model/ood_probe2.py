# -*- coding: utf-8 -*-
"""OOD 拒识探测 v2：用 PlantVillage 中**不在 27 类识别空间**的类作为未知类。
比木薯更严格——同为室内均匀背景，只是类别不在闭集内。
在 val(已知) 选阈值，test(已知) 量误拒，未知类量检出率。
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf, CLASSES27

def build_r50(n):
    from torchvision import models
    net=models.resnet50(weights=None); net.fc=nn.Linear(net.fc.in_features,n); return net

def norm_keys(sd):
    out={}
    for k,v in sd.items():
        if k.startswith(("crop_head.","head_dis.","aux_head.")): continue
        for nm in ("layer1","layer2","layer3","layer4"):
            p=nm+".0.0."
            if k.startswith(p): k=nm+".0."+k[len(p):]; break
        if k.startswith("backbone."): k=k[len("backbone."):]
        out[k]=v
    return out

ap=argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
ap.add_argument("--pv", default="/home/ma-user/work/data/pv/Plant_leave_diseases_dataset_without_augmentation")
ap.add_argument("--limit", type=int, default=40)
ap.add_argument("--out", default="/home/ma-user/work/new/results/ood_detection.json")
a=ap.parse_args()

dev="npu" if torch.npu.is_available() else "cpu"
ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
net=build_r50(len(ck["classes"])); net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.fc=nn.Identity(); net.eval().to(dev)
tf=make_tf(224)

@torch.no_grad()
def feats_dir(root):
    ds=CropSet(root, tf)
    dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=8)
    zs=[]; ys=[]
    for x,y in dl:
        zs.append(net(x.to(dev)).float().cpu().numpy()); ys.extend(y.tolist())
    return np.concatenate(zs), np.array(ys)

@torch.no_grad()
def feats_unknown(pv_root, known):
    """收集 PV 中不在 known 集合的类的图片特征。"""
    files=[]
    for cls in sorted(os.listdir(pv_root)):
        if cls in known: continue
        d=os.path.join(pv_root,cls)
        if not os.path.isdir(d): continue
        fs=[os.path.join(d,f) for f in sorted(os.listdir(d)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        files += fs[:a.limit]
    if not files: return None
    zs=[]
    for i in range(0,len(files),32):
        batch=torch.stack([tf(Image.open(p).convert("RGB")) for p in files[i:i+32]]).to(dev)
        zs.append(net(batch).float().cpu().numpy())
    return np.concatenate(zs), files

print("train features...",flush=True)
tr_z,tr_y=feats_dir(os.path.join(a.data,"train"))
tr_z=tr_z/np.linalg.norm(tr_z,axis=1,keepdims=True)
C=[]
for c in range(27):
    m=tr_y==c
    v=tr_z[m].mean(0) if m.sum() else np.zeros(tr_z.shape[1])
    C.append(v/(np.linalg.norm(v)+1e-9))
C=np.stack(C)
def score(z):
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    return (z@C.T).max(1)

print("id val/test...",flush=True)
va_z,_=feats_dir(os.path.join(a.data,"val")); te_z,_=feats_dir(os.path.join(a.data,"test"))
va_s=score(va_z); te_s=score(te_z)
print(f"ID val maxsim mean={va_s.mean():.4f} p5={np.percentile(va_s,5):.4f}",flush=True)
print(f"ID test maxsim mean={te_s.mean():.4f} p5={np.percentile(te_s,5):.4f}",flush=True)

known=set(CLASSES27)
print("unknown (PV classes not in 27)...",flush=True)
got=feats_unknown(a.pv, known)
res={"meta":{"ckpt":os.path.basename(a.ckpt),
             "method":"max cosine sim to 27 class centers (2048-d avgpool)",
             "note":"unknown classes = PlantVillage classes absent from the 27-class output space"},
     "id":{"val":{"mean":round(float(va_s.mean()),4),"p5":round(float(np.percentile(va_s,5)),4)},
           "test":{"mean":round(float(te_s.mean()),4),"p5":round(float(np.percentile(te_s,5)),4)}},
     "thresholds":{}}
if got is None:
    print("NO unknown samples found"); res["error"]="no unknown samples"
else:
    u_s,ufiles=got
    res["unknown"]={"n":len(u_s),"mean":round(float(u_s.mean()),4),
                    "p50":round(float(np.percentile(u_s,50)),4),
                    "p95":round(float(np.percentile(u_s,95)),4)}
    print(f"UNKNOWN n={len(u_s)} mean={u_s.mean():.4f} p50={np.percentile(u_s,50):.4f} p95={np.percentile(u_s,95):.4f}",flush=True)
    for t in [0.35,0.40,0.45,0.50,0.55,0.60]:
        row={"id_val_reject":round(float((va_s<t).mean()),4),
             "id_test_reject":round(float((te_s<t).mean()),4),
             "unknown_detect":round(float((u_s<t).mean()),4)}
        res["thresholds"][str(t)]=row
        print(t,row,flush=True)
json.dump(res,open(a.out,"w"),indent=2,ensure_ascii=False)
print("wrote",a.out,flush=True)
