# -*- coding: utf-8 -*-
"""路由器单向策略评估：只有判为 Rice 才切到 rice 专家，否则走 v7。
关注：① 已知 27 类被误判为 Rice 的比例（代价）② 真水稻被正确路由的比例（收益）"""
import json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from PIL import Image
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet, make_tf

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

dev = "npu" if torch.npu.is_available() else "cpu"
ck = torch.load("/home/ma-user/work/new/model/checkpoints/crop_router.pth", map_location="cpu", weights_only=False)
crops = ck["crops"]; rice_i = crops.index("Rice")
net = build_r50(len(crops)); net.load_state_dict(norm_keys(ck["model"]), strict=False)
net.eval().to(dev)

# ① 已知 27 类（pd test）→ 多少被误判 Rice
ds = CropSet("/home/ma-user/work/data/pd_v3/test", make_tf(224))
dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
mis = n = 0
with torch.no_grad():
    for x, y in dl:
        p = torch.softmax(net(x.to(dev)), dim=1)
        mis += int((p.argmax(1).cpu() == rice_i).sum()); n += len(y)
res = {"pd_test_n": n, "pd_misroute_to_rice": mis, "pd_misroute_rate": round(mis/n, 4)}
print(f"PlantDoc test 452: 被判 Rice 的 = {mis} ({mis/n:.2%})")

# ② 水稻 holdout → 正确路由率
root = "/home/ma-user/work/data/rice_images"
tot = ok = 0
for c in sorted(os.listdir(root)):
    d = os.path.join(root, c)
    if not os.path.isdir(d): continue
    fs = sorted(os.listdir(d))[-max(1,len(os.listdir(d))//7):]
    for f in fs:
        x = make_tf(224)(Image.open(os.path.join(d,f)).convert("RGB")).unsqueeze(0).to(dev)
        with torch.no_grad():
            pr = int(net(x).argmax(1)[0])
        ok += int(pr == rice_i); tot += 1
res["rice_routed_correctly"] = round(ok/max(tot,1), 4)
res["rice_holdout_n"] = tot
print(f"水稻 holdout {tot}: 正确路由 = {ok} ({ok/max(tot,1):.2%})")

json.dump(res, open("/home/ma-user/work/new/results/eval_crop_router.json","w"), indent=2, ensure_ascii=False)
print("wrote eval_crop_router.json")
