# -*- coding: utf-8 -*-
"""禾医 · 作物分类头（冻结 v7 骨干 + 13 类线性探针）
目的：为"作物条件化解码"提供独立的作物后验，而不是从 27 类 softmax 求和（实测后者无增益）。
协议：只用 train 训练、val 选模型、test 单次评测。
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf, CLASSES27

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

class CropOnly(Dataset):
    """复用 CropSet 的样本清单，但标签换成作物索引。"""
    def __init__(self, root, tf, crop2i):
        base = CropSet(root, tf)
        self.items = [(p, crop2i[CLASSES27[y].split("___")[0]]) for p, y in base.items]
        self.tf = tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y

ap=argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="/home/ma-user/work/new/model/checkpoints/crop_head_v7.pt")
a=ap.parse_args()

dev="npu" if torch.npu.is_available() else "cpu"
crops=sorted({c.split("___")[0] for c in CLASSES27})
c2i={c:i for i,c in enumerate(crops)}
print("crops:",len(crops),crops,flush=True)

ck=torch.load(a.ckpt,map_location="cpu",weights_only=False)
net=build_r50(len(ck["classes"]))
net.load_state_dict(norm_keys(ck["model"]),strict=False)
net.fc=nn.Identity()          # 用 avgpool 后的 2048 维特征
net.eval().to(dev)
for p in net.parameters(): p.requires_grad_(False)

head=nn.Linear(2048,len(crops)).to(dev)
opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
lossf=nn.CrossEntropyLoss()

tf=make_tf(224)
tr=CropOnly(os.path.join(a.data,"train"),tf,c2i)
va=CropOnly(os.path.join(a.data,"val"),tf,c2i)
te=CropOnly(os.path.join(a.data,"test"),tf,c2i)
print("sizes:",len(tr),len(va),len(te),flush=True)

dltr=DataLoader(tr,batch_size=a.bs,shuffle=True,num_workers=8,drop_last=True)
dlva=DataLoader(va,batch_size=a.bs,shuffle=False,num_workers=8)
dlte=DataLoader(te,batch_size=a.bs,shuffle=False,num_workers=8)

def evaluate(dl):
    head.eval(); correct=n=0
    with torch.no_grad():
        for x,y in dl:
            f=net(x.to(dev))
            correct += int((head(f).argmax(1)==y.to(dev)).sum()); n+=len(y)
    return correct/n

best=0.0; best_state=None; hist=[]
for ep in range(1,a.epochs+1):
    head.train(); t0=time.time(); tot=0; nb=0
    for x,y in dltr:
        with torch.no_grad(): f=net(x.to(dev))
        loss=lossf(head(f),y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        tot+=float(loss); nb+=1
    sched.step()
    vacc=evaluate(dlva); hist.append({"epoch":ep,"loss":round(tot/nb,4),"val_crop_acc":round(vacc,4)})
    print(f"ep{ep:02d} loss={tot/nb:.4f} val_crop={vacc:.4f} ({time.time()-t0:.0f}s)",flush=True)
    if vacc>best:
        best=vacc; best_state={k:v.detach().clone() for k,v in head.state_dict().items()}; best_ep=ep

head.load_state_dict(best_state)
test_acc=evaluate(dlte)
print(f"BEST val_crop={best:.4f} (ep{best_ep})  TEST_crop={test_acc:.4f}",flush=True)
torch.save({"gate":best_state,"feat_dim":2048,"crops":crops,"backbone_ckpt":os.path.basename(a.ckpt),
            "val_crop_acc":best,"test_crop_acc":test_acc,"best_epoch":best_ep,
            "selected_on":"val","history":hist}, a.out)
json.dump({"val_crop_acc":best,"test_crop_acc":round(test_acc,4),"best_epoch":best_ep,
           "history":hist,"crops":crops},open(a.out.replace(".pt",".json"),"w"),indent=2)
print("wrote",a.out,flush=True)
