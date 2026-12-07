# -*- coding: utf-8 -*-
"""导出 v7 在 val/test 上的概率矩阵（TTA 224/288 × 翻转），供离线解码实验。"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
try:
    import torch_npu  # noqa: F401  注册 npu 设备后端
except ImportError:
    pass
from torch.utils.data import DataLoader
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf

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
ap.add_argument("--out-dir", default="/home/ma-user/work/new/results")
a=ap.parse_args()

ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
classes=ck["classes"]
net=build_r50(len(classes)); net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.eval().to("npu")

out={}
for split in ["val","test"]:
    root=os.path.join(a.data,split)
    acc_sum=None; labels=None
    combos=[(224,False),(224,True),(288,False),(288,True)]
    for size,flip in combos:
        ds=CropSet(root, make_tf(size,flip))
        dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=4)
        probs=[]; ys=[]
        with torch.no_grad():
            for x,y in dl:
                p=torch.softmax(net(x.to("npu")).float(),dim=1).cpu().numpy()
                probs.append(p); ys.extend(y.tolist())
        p=np.concatenate(probs); labels=np.array(ys)
        acc_sum=p if acc_sum is None else acc_sum+p
        print(f"  {split} {size} flip={flip} done", flush=True)
    out[split]={"probs":(acc_sum/len(combos)).round(5).tolist(),"labels":labels.tolist()}
    o=out[split]
    pred=np.array(o["probs"]).argmax(1); gt=np.array(o["labels"])
    print(f"{split}: n={len(gt)} top1={(pred==gt).mean():.4f}", flush=True)

meta={"classes":classes,"ckpt":os.path.basename(a.ckpt),"tta":"224/288 x flip (4 views)"}
json.dump({"meta":meta,**out}, open(os.path.join(a.out_dir,"probs_v7_tta4.json"),"w"))
print("wrote probs_v7_tta4.json", flush=True)
