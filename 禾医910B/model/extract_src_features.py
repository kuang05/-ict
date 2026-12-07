# -*- coding: utf-8 -*-
"""把源域（PV + pv_extra）也做成 PlantNet 第9层 patch-mean 特征缓存，
好让"混合比例该怎么配"这类问题变成 CPU 上几十秒的事，而不是 30 分钟一轮的 GPU 长跑。

为什么要这一步：`vitmix_push.py` h_mix(ep01) 出来 val .7427 / test .6969，**比 pn9 冻结探针的
.7614/.7146 差**。第一嫌疑人不是"混合域没用"，而是**配比**：
  · h_mix 现在 = PV 14,771 + pv_extra 18,547 + PD-train×3 = 20,160 → **源域 62% / 目标域 38%**；
  · 而 v7 之所以有效的那份配方是 pv_per_class=600 且不重复 pv_extra → **源域 42% / 目标域 58%**。
要扫这个比例，每次都在 GPU 上重推 3.3 万张 518 图太浪费：主干是冻结的（head-only 那档），
特征与训练比例无关，**推一次就能反复换比例、换损失、换重采样在 CPU 上训头**。

设计：
  · 与 `_pn_layer9_cache` 同口径（第 LAYER 层 patch-mean，float16 存 mean/maxv/cls 三份），
    分片落盘 + 已存在即跳过 → 被 timeout 杀掉也能续跑；
  · 自检：先重推 pd_v3/val 的 1,714 张，与既有缓存逐元素比对（max|Δ| 应 <1e-2），
    对不上就说明装配/预处理跟缓存不是同一套，直接中止——否则后面所有比例结论都是假的；
  · 只在 GPU 空着或被授权时跑（单卡 910B 归队列所有）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402
from fusion_rules import DEV, PD  # noqa: E402

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
PV = os.path.join(DATA, "pv", "Plant_leave_diseases_dataset_without_augmentation")
EXTRA = os.path.join(DATA, "pv_extra")
OUT = os.path.join(ROOT, "results", "_src_feature_cache")
SIZE, LAYER = 518, 9
C2I = {c: i for i, c in enumerate(CLASSES27)}
LOG = []


def log(m):
    line = "%s | %s" % (time.strftime("%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    LOG.append(line)


class ListDS(Dataset):
    def __init__(self, items):
        self.items = items
        self.tf = transforms.Compose([
            transforms.Resize(int(SIZE * 1.15)), transforms.CenterCrop(SIZE),
            transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406],
                                                        [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            return self.tf(Image.open(p).convert("RGB")), y
        except Exception:
            return self.tf(Image.new("RGB", (SIZE, SIZE))), y


def scan(root, cap=0):
    items = []
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c)
        if not os.path.isdir(d) or c not in C2I:
            continue
        fs = [f for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if cap:
            fs = fs[:cap]
        items += [(os.path.join(d, f), C2I[c]) for f in fs]
    return items


def build_net():
    """与 vitmix_push / fusion_rules.get_pn 同口径：截断到第 LAYER 层，hook 取 patch-mean。"""
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    sd = load_file(os.path.join(ROOT, "models", "plantnet", "model.safetensors"))
    keep = [k for k in sd if not k.startswith("blocks.") or int(k.split(".")[1]) <= LAYER]
    bb.blocks = nn.Sequential(*list(bb.blocks)[:LAYER + 1])
    bb.load_state_dict({k: v for k, v in sd.items() if k in keep}, strict=False)
    store = {}
    bb.blocks[LAYER].register_forward_hook(lambda m, i, o: store.__setitem__("h", o))
    return bb.eval().to(DEV), store


@torch.no_grad()
def extract(bb, store, items, bs=24):
    mean, mx, cls, ys = [], [], [], []
    dl = DataLoader(ListDS(items), batch_size=bs, shuffle=False, num_workers=10)
    for x, y in dl:
        bb(x.to(DEV))
        h = store["h"].float()
        mean.append(h[:, 1:].mean(1).half().cpu().numpy())
        mx.append(h[:, 1:].max(1).values.half().cpu().numpy())
        cls.append(h[:, 0].half().cpu().numpy())
        ys.append(np.asarray(y))
    return (np.concatenate(mean), np.concatenate(mx), np.concatenate(cls), np.concatenate(ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--pv-cap", type=int, default=0, help="0=全量；按 v7 配方用 600")
    ap.add_argument("--selftest", action="store_true", default=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    bb, store = build_net()

    if a.selftest:
        ref = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "val.npz"), allow_pickle=True)
        items = scan(os.path.join(PD, "val"))
        m, x_, c_, y_ = extract(bb, store, items, bs=16)
        d = float(np.abs(m.astype(np.float32) - ref["mean"].astype(np.float32)).max())
        log("自检 pd_v3/val %d 张 vs 既有缓存：max|Δmean|=%.5f" % (len(items), d))
        if d > 1e-2 or not np.array_equal(y_, ref["y"]):
            log("中止：装配与既有缓存不同口径（Δ=%.5f, 标签一致=%s）" %
                (d, bool(np.array_equal(y_, ref["y"]))))
            json.dump({"aborted": "selftest", "max_abs_diff": d, "log": LOG},
                      open(os.path.join(ROOT, "results", "src_feature_cache.json"), "w"),
                      ensure_ascii=False, indent=1)
            return

    for tag, root, cap in (("pv", PV, a.pv_cap or 600), ("extra", EXTRA, 0),
                           ("pdtrain", os.path.join(PD, "train"), 0)):
        dst = os.path.join(OUT, tag + ".npz")
        if os.path.exists(dst):
            log("%s 缓存已存在，跳过" % tag)
            continue
        items = scan(root, cap)
        log("开始抽 %s：%d 张（cap=%s）" % (tag, len(items), cap))
        t0 = time.time()
        m, x_, c_, y_ = extract(bb, store, items, bs=a.bs)
        np.savez_compressed(dst, mean=m, maxv=x_, cls=c_, y=y_)
        log("%s 完成：%d 张 %.4f MB 用时 %.0fs" % (tag, len(items), os.path.getsize(dst) / 1e6,
                                                  time.time() - t0))
        json.dump({"done": [t for t in ("pv", "extra", "pdtrain") if os.path.exists(
            os.path.join(OUT, t + ".npz"))], "log": LOG},
            open(os.path.join(ROOT, "results", "src_feature_cache.json"), "w"),
            ensure_ascii=False, indent=1)
    log("全部完成")


if __name__ == "__main__":
    main()
