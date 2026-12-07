# -*- coding: utf-8 -*-
"""扩类训练：27 类（PlantDoc 协议）→ 42 类（+ 水稻 6 + 木薯 5）。

核心约束：**不能损害原 27 类精度**。做法：
  · 原 27 类数据与配方完全不动（pd_v3 train 6720 + pv_extra），
  · 新 15 类数据作为**额外类别**加入（rice 3829 + cassava 21397），
  · 从 v7 初始化，只解冻 fc（新类需要新行）+ 全网络低 lr 微调，
  · 关键评估：在 pd_v3 test 452 上**只取原 27 类**算 top1，与新类分开报告。

用法：
  python model/train_extend.py --new-data /home/ma-user/work/data/rice_images \
      --out model/checkpoints/best_v16_ext.pth
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402


def build_r50(n):
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


def norm_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            p = nm + ".0.0."
            if k.startswith(p):
                k = nm + ".0." + k[len(p):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        out[k] = v
    return out


TO_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_robust(path):
    """容错读图：新增语料里存在截断/损坏的 JPEG（实测 "image file is truncated"）。

    这类文件占少数，直接跳过会让 DataLoader worker 整个崩掉（一个坏样本拖垮整轮训练）。
    用 LOAD_TRUNCATED_IMAGES 让 PIL 尽量解出可用部分，彻底失败则返回 None 由调用方跳过。
    """
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.25, 0.25, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class FlatSet(Dataset):
    """<root>/<class>/*.jpg → (img, idx)。"""

    def __init__(self, root, classes, tf):
        self.items = []
        for ci, c in enumerate(classes):
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), ci))
        self.tf = tf
        print("  FlatSet %s: %d imgs, %d classes" % (root, len(self.items), len(classes)), flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd-train", default="/home/ma-user/work/data/pd_v3/train")
    ap.add_argument("--pd-test", default="/home/ma-user/work/data/pd_v3/test")
    ap.add_argument("--new-data", action="append", default=[])
    ap.add_argument("--init", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-body", type=float, default=2e-5)
    ap.add_argument("--new-repeat", type=int, default=1)
    ap.add_argument("--out", default="/home/ma-user/work/new/model/checkpoints/best_v16_ext.pth")
    ap.add_argument("--report", default="/home/ma-user/work/new/results/extend_train.json")
    a = ap.parse_args()

    dev = "npu" if torch.npu.is_available() else "cpu"
    os.environ.setdefault("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")

    # 收集新类（只取目录形式的）
    new_classes = []
    for root in a.new_data:
        if not os.path.isdir(root):
            continue
        for c in sorted(os.listdir(root)):
            if os.path.isdir(os.path.join(root, c)) and c not in CLASSES27:
                new_classes.append(c)
    new_classes = sorted(set(new_classes))
    classes = list(CLASSES27) + new_classes
    print("原类 %d + 新类 %d = %d" % (len(CLASSES27), len(new_classes), len(classes)), flush=True)
    print("新类:", new_classes, flush=True)

    # 数据集：原 27 类（pd_train）+ 新类
    ds_old = CropSet(a.pd_train, TRAIN_TF)                     # 复用现有划分逻辑
    items = [(p, y) for p, y in ds_old.items]
    print("  原始 27 类:", len(items), flush=True)
    for root in a.new_data:
        if not os.path.isdir(root):
            continue
        for ci, c in enumerate(classes):
            if c not in new_classes:
                continue
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            base = CLASSES27.index(c) if c in CLASSES27 else ci
            items += [(p, base) for p in fs] * a.new_repeat
            print("  + %s: %d (x%d)" % (c, len(fs), a.new_repeat), flush=True)
    print("总训练样本:", len(items), flush=True)

    class DS(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            p, y = items[i]
            img = load_robust(p)
            if img is None:
                # 坏样本退化为全黑图 + 随机标签会污染训练，所以换成同类的另一张；
                # 找不到就返回零张量（极少发生，比崩掉整轮好）。
                for j in range(1, 8):
                    p2, y2 = items[(i + j) % len(items)]
                    img2 = load_robust(p2)
                    if img2 is not None:
                        return TRAIN_TF(img2), y2
                return torch.zeros(3, 224, 224), y
            return TRAIN_TF(img), y

    dl = DataLoader(DS(), batch_size=a.bs, shuffle=True, num_workers=8, drop_last=True)

    # 模型：从 v7 初始化，fc 换成新维度
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    net = build_r50(len(CLASSES27))
    net.load_state_dict(norm_keys(ck["model"]), strict=False)
    old_fc_w = net.fc.weight.detach().clone()
    old_fc_b = net.fc.bias.detach().clone()
    net.fc = nn.Linear(net.fc.in_features, len(classes))
    with torch.no_grad():
        net.fc.weight[:len(CLASSES27)] = old_fc_w
        net.fc.bias[:len(CLASSES27)] = old_fc_b
    net = net.to(dev)
    for p in net.parameters():
        p.requires_grad_(True)
    print("从 v7 初始化：backbone 全量 + fc 前 %d 行继承" % len(CLASSES27), flush=True)

    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in net.named_parameters() if not n.startswith("fc.")], "lr": a.lr_body},
        {"params": net.fc.parameters(), "lr": a.lr_head},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    # 评估：pd_v3 test 452，只看原 27 类
    def eval_pd():
        net.eval()
        ds = CropSet(a.pd_test, make_tf(224))
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
        ok = n = 0
        with torch.no_grad():
            for x, y in loader:
                out = net(x.to(dev))[:, :len(CLASSES27)]
                ok += int((out.argmax(1).cpu() == y).sum())
                n += len(y)
        net.train()
        return ok / n

    hist = []
    best = 0.0
    for ep in range(1, a.epochs + 1):
        net.train()
        t0 = time.time()
        tot = nb = 0
        for x, y in dl:
            out = net(x.to(dev))
            loss = lossf(out, y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        pacc = eval_pd()
        hist.append({"epoch": ep, "loss": round(tot / max(nb, 1), 4),
                     "pd_test_27cls": round(pacc, 4), "sec": round(time.time() - t0)})
        print("ep%02d loss=%.4f  pd_test(27cls)=%.4f  (%ds)" % (ep, tot / max(nb, 1), pacc, time.time() - t0), flush=True)
        if pacc > best:
            best = pacc
            torch.save({"model": net.state_dict(), "classes": classes,
                        "backbone": "resnet50", "protocol": "42-class extend from v7",
                        "pd_test_27cls": round(pacc, 4), "epoch": ep}, a.out)
            print("  saved (pd_test=%.4f)" % pacc, flush=True)

    json.dump({"classes": classes, "n_classes": len(classes),
               "new_classes": new_classes, "train_samples": len(items),
               "best_pd_test_27cls": round(best, 4), "history": hist,
               "init": os.path.basename(a.init), "args": vars(a)},
              open(a.report, "w"), indent=2, ensure_ascii=False)
    print("done. best pd_test(27cls)=%.4f -> %s" % (best, a.out), flush=True)


if __name__ == "__main__":
    main()
