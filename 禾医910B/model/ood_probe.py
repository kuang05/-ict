# -*- coding: utf-8 -*-
"""OOD 拒识可行性探测：用 27 类训练集特征的类中心距离做 OOD 检测。
在 val(已知类) 上选阈值，在木薯(未知类) 上验证拒识率，同时在 test 上看误拒率。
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
ap.add_argument("--ood-roots", default="/home/ma-user/work/data/cassava_kaggle/data,/home/ma-user/work/data/rice")
ap.add_argument("--out", default="/home/ma-user/work/new/results/ood_detection.json")
a=ap.parse_args()

dev="npu" if torch.npu.is_available() else "cpu"
ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
net=build_r50(len(ck["classes"])); net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.fc=nn.Identity(); net.eval().to(dev)

@torch.no_grad()
def feats_dir(root, tf=make_tf(224)):
    ds=CropSet(root, tf)
    if len(ds)==0: return None
    dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=8)
    zs=[]; ys=[]
    for x,y in dl:
        zs.append(net(x.to(dev)).float().cpu().numpy()); ys.extend(y.tolist())
    return np.concatenate(zs), np.array(ys)

@torch.no_grad()
def feats_flat(root, limit_per_dir=60):
    """任意目录结构（无 label 也可），返回特征。"""
    files=[]
    for cls in sorted(os.listdir(root)):
        d=os.path.join(root,cls)
        if not os.path.isdir(d): continue
        fs=[os.path.join(d,f) for f in sorted(os.listdir(d)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        files += fs[:limit_per_dir]
    if not files: return None
    tf=make_tf(224); zs=[]
    for i in range(0,len(files),32):
        batch=torch.stack([tf(Image.open(p).convert("RGB")) for p in files[i:i+32]]).to(dev)
        zs.append(net(batch).float().cpu().numpy())
    return np.concatenate(zs), files

print("collecting train features...",flush=True)
tr_z, tr_y = feats_dir(os.path.join(a.data,"train"))
# 类中心（归一化后的特征方向）
tr_z = tr_z/np.linalg.norm(tr_z,axis=1,keepdims=True)
centers=[]
for c in range(27):
    m=tr_y==c
    v=tr_z[m].mean(0) if m.sum() else np.zeros(tr_z.shape[1])
    centers.append(v/(np.linalg.norm(v)+1e-9))
C=np.stack(centers)   # (27,2048)

def scores(z):
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    sim=z@C.T
    return sim.max(1)          # 与最近类中心的余弦相似度

print("val/test/id...",flush=True)
va_z,_=feats_dir(os.path.join(a.data,"val")); te_z,_=feats_dir(os.path.join(a.data,"test"))
id_s=scores(te_z)
print(f"ID(test) maxsim: mean={id_s.mean():.4f} p5={np.percentile(id_s,5):.4f} p1={np.percentile(id_s,1):.4f}",flush=True)

ood={}
for root in a.ood_roots.split(","):
    root=root.strip()
    if not os.path.isdir(root): continue
    got=feats_flat(root)
    if got is None: continue
    z,files=got
    s=scores(z)
    ood[root]=s
    print(f"OOD {os.path.basename(root)}: n={len(s)} maxsim mean={s.mean():.4f} p95={np.percentile(s,95):.4f}",flush=True)

res={"meta":{"ckpt":os.path.basename(a.ckpt),"method":"max cosine sim to 27 class centers (v7 2048-d avgpool)"},
     "id_test":{"mean":round(float(id_s.mean()),4),"p1":round(float(np.percentile(id_s,1)),4),
                "p5":round(float(np.percentile(id_s,5)),4)},
     "thresholds":{}}
for t in [0.40,0.45,0.50,0.55,0.60,0.65,0.70]:
    row={"id_reject_rate":round(float((id_s<t).mean()),4)}
    for k,s in ood.items():
        row["ood_"+os.path.basename(k)+"_detect"]=round(float((s<t).mean()),4)
    res["thresholds"][str(t)]=row
    print(t,row,flush=True)
json.dump(res,open(a.out,"w"),indent=2,ensure_ascii=False)
print("wrote",a.out,flush=True)
