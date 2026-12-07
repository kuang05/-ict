# -*- coding: utf-8 -*-
"""水稻专用 6 类模型（冻结 v7 backbone 之外的独立分支；用 v7 做初始化）。
目的：验证"专用模型"能否既保住 PlantDoc 又能识别水稻。"""
import json, os, sys, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import models, transforms
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

TF_TR = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.25,0.25,0.2,0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
TF_VA = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def build_r50(n):
    net = models.resnet50(weights=None); net.fc = nn.Linear(net.fc.in_features, n); return net

def norm_keys(sd):
    out = {}
    for k,v in sd.items():
        if k.startswith(("crop_head.","head_dis.","aux_head.")): continue
        for nm in ("layer1","layer2","layer3","layer4"):
            p = nm+".0.0."
            if k.startswith(p): k = nm+".0."+k[len(p):]; break
        if k.startswith("backbone."): k = k[len("backbone."):]
        out[k]=v
    return out

root = "/home/ma-user/work/data/rice_images"
classes = sorted(os.listdir(root))
print("classes:", classes, flush=True)

items = {"train": [], "val": []}
for ci,c in enumerate(classes):
    d = os.path.join(root,c)
    fs = sorted(os.listdir(d))
    cut = int(len(fs)*0.85)
    items["train"] += [(os.path.join(d,f), ci) for f in fs[:cut]]
    items["val"]   += [(os.path.join(d,f), ci) for f in fs[cut:]]
print("train:", len(items["train"]), "val:", len(items["val"]), flush=True)

class DS(Dataset):
    def __init__(self, it, tf): self.it=it; self.tf=tf
    def __len__(self): return len(self.it)
    def __getitem__(self, i):
        p,y = self.it[i]
        return self.tf(Image.open(p).convert("RGB")), y

dev = "npu" if torch.npu.is_available() else "cpu"
net = build_r50(27)
ck = torch.load("/home/ma-user/work/new/model/checkpoints/best_v7.pth", map_location="cpu", weights_only=False)
net.load_state_dict(norm_keys(ck["model"]), strict=False)
net.fc = nn.Linear(net.fc.in_features, len(classes))
net.to(dev)
print("从 v7 backbone 初始化（fc 全新）", flush=True)

dltr = DataLoader(DS(items["train"], TF_TR), batch_size=48, shuffle=True, num_workers=8, drop_last=True)
dlva = DataLoader(DS(items["val"], TF_VA), batch_size=64, shuffle=False, num_workers=8)
lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

def ev():
    net.eval(); ok=n=0
    with torch.no_grad():
        for x,y in dlva:
            ok += int((net(x.to(dev)).argmax(1).cpu()==y).sum()); n+=len(y)
    net.train(); return ok/n

best=0; hist=[]
for ep in range(1,11):
    t0=time.time(); tot=nb=0
    for x,y in dltr:
        o=net(x.to(dev)); loss=lossf(o,y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss); nb+=1
    sched.step(); a=ev(); hist.append({"ep":ep,"loss":round(tot/nb,4),"val":round(a,4)})
    print(f"ep{ep:02d} loss={tot/nb:.4f} val={a:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if a>best:
        best=a
        torch.save({"model":net.state_dict(),"classes":classes,"backbone":"resnet50",
                    "protocol":"rice-6cls from v7 backbone","val":round(a,4)}, 
                   "/home/ma-user/work/new/model/checkpoints/best_rice6.pth")
        print("  saved", flush=True)
json.dump({"classes":classes,"best_val":round(best,4),"history":hist,"n_train":len(items["train"])},
          open("/home/ma-user/work/new/results/train_rice6.json","w"), indent=2, ensure_ascii=False)
print("BEST rice6 val=%.4f"%best, flush=True)
