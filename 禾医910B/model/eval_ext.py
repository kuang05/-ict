# -*- coding: utf-8 -*-
"""评测 33 类模型：① 原 27 类（pd_v3 test）② 新 6 类（rice holdout）。
同时看"新类是否被正确识别"与"旧类是否被新类抢走"。"""
import json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf

def build_r50(n):
    from torchvision import models
    net = models.resnet50(weights=None); net.fc = nn.Linear(net.fc.in_features, n); return net

def norm_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")): continue
        for nm in ("layer1","layer2","layer3","layer4"):
            p = nm + ".0.0."
            if k.startswith(p): k = nm + ".0." + k[len(p):]; break
        if k.startswith("backbone."): k = k[len("backbone."):]
        out[k] = v
    return out

dev = "npu" if torch.npu.is_available() else "cpu"
ck = torch.load("/home/ma-user/work/new/model/checkpoints/best_v16_ext.pth", map_location="cpu", weights_only=False)
classes = ck["classes"]
net = build_r50(len(classes)); net.load_state_dict(norm_keys(ck["model"]), strict=False)
net.eval().to(dev)
print("classes:", len(classes), "| npu:", dev)

res = {"ckpt": "best_v16_ext.pth", "n_classes": len(classes)}

# ① 原 27 类：pd test，限制到前 27 维 argmax
ds = CropSet("/home/ma-user/work/data/pd_v3/test", make_tf(224))
dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
ok = n = 0
with torch.no_grad():
    for x, y in dl:
        out = net(x.to(dev))
        # 两种口径：A) 只在 27 类里取argmax；B) 全 33 类取argmax（新类会抢走样本）
        ok_a = int((out[:, :27].argmax(1).cpu() == y).sum())
        ok_b = int((out.argmax(1).cpu() == y).sum())
        ok += ok_a; n += len(y)
        res.setdefault("pd_27cls_restricted", 0)
        res["pd_27cls_restricted"] += ok_a
        res.setdefault("pd_33cls_full", 0)
        res["pd_33cls_full"] += ok_b
res["pd_27cls_restricted"] = round(res["pd_27cls_restricted"]/n, 4)
res["pd_33cls_full"] = round(res["pd_33cls_full"]/n, 4)
print("pd test 27cls(argmax over 27):", res["pd_27cls_restricted"])
print("pd test argmax over 33     :", res["pd_33cls_full"])

# ② 新 6 类：rice 每类后 15% 作为 holdout（不参与训练）
rice_root = "/home/ma-user/work/data/rice_images"
new_names = [c for c in classes if c.startswith("Rice___")]
correct = tot = 0
per = {}
for c in new_names:
    d = os.path.join(rice_root, c)
    if not os.path.isdir(d): continue
    fs = sorted(os.listdir(d))[-max(1, len(os.listdir(d))//7):]
    ci = classes.index(c)
    k = 0
    for f in fs:
        img = Image.open(os.path.join(d, f)).convert("RGB")
        x = make_tf(224)(img).unsqueeze(0).to(dev)
        with torch.no_grad():
            pred = int(net(x).argmax(1)[0])
        k += int(pred == ci); tot += 1
    per[c] = {"n": len(fs), "acc": round(k/len(fs), 4)}
    correct += k
res["rice_holdout"] = {"n": tot, "acc": round(correct/max(tot,1), 4), "per_class": per}
print("rice holdout acc:", res["rice_holdout"]["acc"], "n=", tot)
for c, v in per.items(): print(f"  {c}: {v['acc']} (n={v['n']})")

json.dump(res, open("/home/ma-user/work/new/results/eval_v16_ext.json", "w"), indent=2, ensure_ascii=False)
print("wrote eval_v16_ext.json")
