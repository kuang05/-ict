# -*- coding: utf-8 -*-
"""910B 批量吞吐对照: batch size 对 ms/img 的影响（fp32）。
回答"单卡如何用好 910B"——单图延迟 vs 批处理吞吐的取舍。"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf
from eval_safety import pick_device

def build_r50(n):
    from torchvision import models
    net = models.resnet50(weights=None); net.fc = nn.Linear(net.fc.in_features, n); return net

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
ap.add_argument("--out", default="/home/ma-user/work/new/results/npu_batch_bench.json")
a=ap.parse_args()

dev=pick_device(); ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
net=build_r50(len(ck["classes"])); net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.eval().to(dev)
ds=CropSet(os.path.join(a.data,"test"), make_tf(224,False))

res={"meta":{"device":dev,"n":len(ds),"ckpt":os.path.basename(a.ckpt),"protocol":"single-view 224, fp32"},"batches":{}}
for bs in [1,8,16,32,64]:
    dl=DataLoader(ds,batch_size=bs,shuffle=False,num_workers=4)
    # warmup
    with torch.no_grad():
        for i,(x,_) in enumerate(dl):
            net(x.to(dev)); torch.npu.synchronize()
            if i>=1: break
    n=0; t0=time.time()
    with torch.no_grad():
        for x,_ in dl:
            net(x.to(dev)); torch.npu.synchronize(); n+=len(x)
    dt=time.time()-t0
    res["batches"][str(bs)]={"ms_per_img":round(dt/n*1000,2),"images_per_s":round(n/dt,1),"n":n}
    print(f"bs={bs:4d}: {dt/n*1000:7.2f} ms/img  {n/dt:6.1f} img/s", flush=True)
json.dump(res,open(a.out,"w"),indent=2,ensure_ascii=False)
print("wrote",a.out)
