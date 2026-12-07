# -*- coding: utf-8 -*-
"""作物路由器：16 类作物分类（Apple/Cherry/Corn/Grape/Peach/Pepper/Potato/
Raspberry/Soybean/Squash/Strawberry/Tomato/Blueberry + Rice + Cassava）。
用途：先判作物，再路由到对应专家模型（v7 27类 / rice6）。
训练数据：pd_v3 train（27类）+ rice_images（6类）+ cassava（5类）。
"""
import json, os, sys, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFile
from torchvision import models, transforms
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet

TF_TR = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.25,0.25,0.2,0.05),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
TF_VA = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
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

ROOTS = {
    "pd": "/home/ma-user/work/data/pd_v3",
    "rice": "/home/ma-user/work/data/rice_images",
    "cassava": "/home/ma-user/work/data/cassava_images",
}
# 收集样本 (path, crop)
samples = {"train": [], "val": []}
for split in ("train","val"):
    ds = CropSet(os.path.join(ROOTS["pd"], split), TF_TR if split=="train" else TF_VA)
    for p, y in ds.items:
        samples[split].append((p, CLASSES27[y].split("___")[0]))
for name in ("rice","cassava"):
    root = ROOTS[name]
    if not os.path.isdir(root): 
        print("skip (missing):", name, flush=True); continue
    for c in sorted(os.listdir(root)):
        d = os.path.join(root,c)
        if not os.path.isdir(d): continue
        fs = sorted(os.listdir(d)); cut = int(len(fs)*0.85)
        for f in fs[:cut]: samples["train"].append((os.path.join(d,f), c.split("___")[0]))
        for f in fs[cut:]: samples["val"].append((os.path.join(d,f), c.split("___")[0]))

crops = sorted({c for s in samples.values() for _,c in s})
c2i = {c:i for i,c in enumerate(crops)}
print("crops:", len(crops), crops, flush=True)
for s in ("train","val"):
    print(s, len(samples[s]), flush=True)

class DS(Dataset):
    def __init__(self, it, tf): self.it=it; self.tf=tf
    def __len__(self): return len(self.it)
    def __getitem__(self, i):
        p,c = self.it[i]
        try: img = Image.open(p).convert("RGB")
        except Exception:
            for j in range(1,6):
                p2,c2 = self.it[(i+j)%len(self.it)]
                try: return self.tf(Image.open(p2).convert("RGB")), c2i[c2]
                except Exception: continue
            return torch.zeros(3,224,224), c2i[c]
        return self.tf(img), c2i[c]

dev = "npu" if torch.npu.is_available() else "cpu"
net = build_r50(27)
ck = torch.load("/home/ma-user/work/new/model/checkpoints/best_v7.pth", map_location="cpu", weights_only=False)
net.load_state_dict(norm_keys(ck["model"]), strict=False)
net.fc = nn.Linear(net.fc.in_features, len(crops)); net.to(dev)
print("从 v7 backbone 初始化", flush=True)

dltr = DataLoader(DS(samples["train"], TF_TR), batch_size=48, shuffle=True, num_workers=8, drop_last=True)
dlva = DataLoader(DS(samples["val"], TF_VA), batch_size=64, shuffle=False, num_workers=8)
lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)

def ev():
    net.eval(); ok=n=0
    with torch.no_grad():
        for x,y in dlva:
            ok += int((net(x.to(dev)).argmax(1).cpu()==y).sum()); n+=len(y)
    net.train(); return ok/n

best=0; hist=[]
for ep in range(1,9):
    t0=time.time(); tot=nb=0
    for x,y in dltr:
        o=net(x.to(dev)); loss=lossf(o,y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss); nb+=1
    sched.step(); a=ev(); hist.append({"ep":ep,"loss":round(tot/nb,4),"val":round(a,4)})
    print(f"ep{ep:02d} loss={tot/nb:.4f} val_crop={a:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if a>best:
        best=a
        torch.save({"model":net.state_dict(),"crops":crops,"backbone":"resnet50",
                    "protocol":"crop router 16-class from v7","val_crop":round(a,4)},
                   "/home/ma-user/work/new/model/checkpoints/crop_router.pth")
        print("  saved", flush=True)
json.dump({"crops":crops,"best_val":round(best,4),"history":hist,
           "n_train":len(samples["train"]),"n_val":len(samples["val"])},
          open("/home/ma-user/work/new/results/train_crop_router.json","w"), indent=2, ensure_ascii=False)
print("BEST crop router val=%.4f"%best, flush=True)
