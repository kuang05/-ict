# -*- coding: utf-8 -*-
"""TTA 尺度集搜索：在 val 上选最优尺度组合，test 单次评测。
回答"224/288 是不是最优"——此前尺度是凭经验定的，没有验证。"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf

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
ap.add_argument("--out", default="/home/ma-user/work/new/results/tta_scale_search.json")
a=ap.parse_args()

dev="npu" if torch.npu.is_available() else "cpu"
ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
net=build_r50(len(ck["classes"])); net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.eval().to(dev)

SIZES=[192,224,256,288,320,352]
CACHE={}
for split in ["val","test"]:
    root=os.path.join(a.data,split)
    for size in SIZES:
        for flip in (False,True):
            ds=CropSet(root,make_tf(size,flip)); dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=8)
            ps=[]; ys=[]
            with torch.no_grad():
                for x,y in dl:
                    ps.append(torch.softmax(net(x.to(dev)).float(),dim=1).cpu().numpy()); ys.extend(y.tolist())
            CACHE[(split,size,flip)]=(np.concatenate(ps), np.array(ys))
            print(f"{split} {size} flip={flip}",flush=True)

def acc(split, sizes, flips=(False,True)):
    acc_sum=None; y=None
    for s in sizes:
        for f in flips:
            p,yy=CACHE[(split,s,f)]
            acc_sum=p if acc_sum is None else acc_sum+p
            y=yy
    return float((acc_sum.argmax(1)==y).mean())

def ece(probs, gts, bins=15):
    pred=probs.argmax(1); conf=probs.max(1)
    ok=(pred==gts); out=0.0; n=len(gts)
    for i in range(bins):
        lo,hi=i/bins,(i+1)/bins
        m=(conf>lo)&(conf<=hi)
        if m.sum(): out+=m.sum()/n*abs(ok[m].mean()-conf[m].mean())
    return out

cands=[[224],[288],[224,288],[224,288,352],[256,320],[224,256,288,320],
       [192,224,256,288,320,352],[224,320],[288,352],[256],[320]]
res={"protocol":"尺度仅在 val 选; test 单次; flip=[F,T]","sizes_tested":SIZES,"candidates":{}}
best=(None,-1)
for c in cands:
    v=acc("val",c)
    res["candidates"]["+".join(map(str,c))]={"val_top1":round(v,4)}
    print("val",c,round(v,4),flush=True)
    if v>best[1]: best=(c,v)
res["selected"]="+".join(map(str,best[0]))
tv=acc("test",best[0])
print("SELECTED",best[0],"val",best[1],"test",tv,flush=True)
# test 上跑基线 224+288 做对照
t_base=acc("test",[224,288])
res["test_at_selected"]={"sizes":best[0],"top1":round(tv,4)}
res["test_baseline_224_288"]=round(t_base,4)
res["selected_val"]=round(best[1],4)
json.dump(res,open(a.out,"w"),indent=2,ensure_ascii=False)
print("wrote",a.out,flush=True)
