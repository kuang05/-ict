# -*- coding: utf-8 -*-
"""交付路径的**批量**复核：用 app/vision.py 的真实组件，一次性在 452 张上出概率。

为什么不直接用 verify_deploy.py：它逐张调 predict()，best 档（TTA4 + DINOv2 + PlantNet@518）
在 CPU 上要 40s/张 → 5 小时，且逐张调用会反复触发 OpenBLAS/OpenMP 冲突警告。
本脚本把预处理批量做、模型只加载一次，几分钟即可完成，且**组件与参数完全取自 app/vision.py**
（不是另写一份），因此数字可信。

与实验口径的对应关系：
  · v7      : 4 视图 TTA（已用 model/tta_equiv.py 证明与 four_way_fusion 逐位等价，误差 0）
  · DINOv2  : 单视图 256/224 + 探针（与 app 一致）
  · PlantNet: 518 + layer9 patch-mean + 3 种子探针（与 app 一致）
  · 融合    : FUSE_W_V7/W_DINO/W_PN（直接读 app 的常量）

产出 results/deploy_verify_batch.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, HERE)

from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

import vision  # noqa: E402
from eval_v3 import CLASSES27  # noqa: E402

DEV = os.environ.get("HEYI_DEV", "cpu")
if DEV == "npu":
    try:
        if not torch.npu.is_available():
            DEV = "cpu"
    except Exception:
        DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Raw(Dataset):
    def __init__(self, root):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return Image.open(p).convert("RGB"), y


def mkdl(ds, bs):
    # PIL Image 不能被 default_collate 处理，必须自定义 collate 返回 (imgs, ys)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=int(os.environ.get('DVB_WORKERS','4')),
                      collate_fn=lambda b: ([x[0] for x in b], [x[1] for x in b]))


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def v7_probs(net, ds, tta, bs=24):
    """v7 概率。必须与 model/four_way_fusion.py::get_v7 完全同口径，
    否则交付数字与实验数字对不上（实测差 0.44pp，2 张）。

    关键细节（都是踩过的坑）：
      1. 是**逐视图 softmax 后平均概率**，不是"平均 logits 再 softmax"——
         两者不等价（softmax 非线性），后者实测会让 v7 掉 0.45pp。
      2. 翻转要在 CenterCrop **之后**做（make_tf 里 flip 是最后一步），
         先翻转再 crop 会在某些图上取到不同区域。
    """
    sizes = ((224, False), (224, True), (288, False), (288, True)) if tta else ((224, False),)
    ys = np.concatenate([np.atleast_1d(np.array(y)).ravel()
                         for _, y in mkdl(ds, bs)])
    prob_sum = None
    for size, flip in sizes:
        tf = transforms.Compose([
            transforms.Resize(int(size * 1.15)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(*IMNET)])
        out = []
        with torch.no_grad():
            for imgs, _ in mkdl(ds, bs):
                if flip:
                    imgs = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs]
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                out.append(torch.softmax(net(x).float(), 1).cpu().numpy())
        p = np.concatenate(out)
        prob_sum = p if prob_sum is None else prob_sum + p
    return prob_sum / len(sizes), ys


def dino_probs(eng, ds, bs=24):
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(), transforms.Normalize(*IMNET)])
    out, ys = [], []
    with torch.no_grad():
        for imgs, y in mkdl(ds, bs):
            x = torch.stack([tf(im) for im in imgs]).to(DEV)
            z = eng.dino["backbone"](pixel_values=x).last_hidden_state[:, 0]
            pl = z @ eng.dino["w"].T + eng.dino["b"]
            out.append(torch.softmax(pl, 1).float().cpu().numpy())
            ys.append(np.array(y))
    return np.concatenate(out), np.concatenate(ys)


def pn_probs(eng, ds, bs=8):
    """复现 app/vision.py 里的 PlantNet 分支：layer9 patch-mean → 3 探针逐 softmax 后平均。"""
    size = vision.PLANTNET_SIZE
    layer = vision.PLANTNET_LAYER
    tf = transforms.Compose([transforms.Resize(int(size * 1.15)),
                             transforms.CenterCrop(size),
                             transforms.ToTensor(), transforms.Normalize(*IMNET)])
    bb = eng.plantnet["backbone"]
    bi = min(layer, len(bb.blocks) - 1)
    W, B = eng.plantnet["w"], eng.plantnet["b"]
    grabbed = {}

    def hk(m, i, o):
        grabbed["h"] = o[0] if isinstance(o, tuple) else o

    out, ys = [], []
    hd = bb.blocks[bi].register_forward_hook(hk)
    try:
        with torch.no_grad():
            for imgs, y in mkdl(ds, bs):
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                grabbed.clear()
                bb(x)
                t = grabbed["h"][:, 1:].float().mean(1)
                if W.dim() == 3:                     # 多探针：逐探针 softmax 后平均
                    ps_ = torch.stack([torch.softmax(t @ W[i].T + B[i], dim=1)
                                       for i in range(W.shape[0])])
                    p = ps_.mean(0)
                else:
                    p = torch.softmax(t @ W.T + B, dim=1)
                out.append(p.float().cpu().numpy())
                ys.append(np.array(y))
    finally:
        hd.remove()
    return np.concatenate(out), np.concatenate(ys)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    eng = vision.get_engine()
    ds = Raw(os.path.join(PD, split))
    print("n=%d quality=%s TTA=%s dino=%s pn=%s"
          % (len(ds), vision._QUALITY, vision.TTA_ON,
             eng.dino is not None, eng.plantnet is not None), flush=True)

    pc = os.path.join(ROOT, "cache", "dvb_%s_%s.npz" % (split, vision._QUALITY))
    cache = {}
    if os.path.exists(pc):
        cache = dict(np.load(pc, allow_pickle=True))
        print("[cache] %s" % pc, flush=True)

    eng.net.to(DEV)
    if eng.dino is not None:
        eng.dino["backbone"].to(DEV)
    if eng.plantnet is not None:
        eng.plantnet["backbone"].to(DEV)

    t0 = time.time()
    if "v7" in cache:
        pv, ys = cache["v7"], cache["ys"]
        print("v7 [cache] acc=%.4f" % acc(pv, ys), flush=True)
    else:
        pv, ys = v7_probs(eng.net, ds, vision.TTA_ON)
        os.makedirs(os.path.dirname(pc), exist_ok=True)
        np.savez_compressed(pc, v7=pv, ys=ys)
        print("v7 done %.1fs acc=%.4f" % (time.time() - t0, acc(pv, ys)), flush=True)

    parts = [vision.FUSE_W_V7 * pv]
    wsum = vision.FUSE_W_V7
    detail = {"v7": round(acc(pv, ys), 4)}

    if eng.dino is not None:
        t0 = time.time()
        if "dino" in cache:
            pd_, yd = cache["dino"], ys
            print("dino [cache] acc=%.4f" % acc(pd_, ys), flush=True)
        else:
            pd_, yd = dino_probs(eng, ds)
        if int((yd != ys).sum()) != 0:
            raise RuntimeError("dino 标签顺序不一致")
        np.savez_compressed(pc, v7=pv, ys=ys, dino=pd_)
        parts.append(vision.FUSE_W_DINO * pd_)
        wsum += vision.FUSE_W_DINO
        detail["dino"] = round(acc(pd_, ys), 4)
        print("dino done %.1fs acc=%.4f" % (time.time() - t0, detail["dino"]), flush=True)
        if eng.plantnet is None:
            # 两路时按 app 的实际公式：(1-DINO_W)*v7 + DINO_W*dino
            parts = [(1 - vision.DINO_W) * pv, vision.DINO_W * pd_]
            wsum = 1.0

    if eng.plantnet is not None:
        t0 = time.time()
        if "pn" in cache:
            pp, yp = cache["pn"], ys
            print("plantnet [cache] acc=%.4f" % acc(pp, ys), flush=True)
        else:
            pp, yp = pn_probs(eng, ds)
        if int((yp != ys).sum()) != 0:
            raise RuntimeError("plantnet 标签顺序不一致")
        np.savez_compressed(pc, v7=pv, ys=ys,
                            **({"dino": pd_} if "dino" in cache or eng.dino else {}),
                            pn=pp)
        parts.append(vision.FUSE_W_PN * pp)
        wsum += vision.FUSE_W_PN
        detail["plantnet"] = round(acc(pp, ys), 4)
        detail["plantnet_fused"] = True
        print("plantnet done %.1fs acc=%.4f" % (time.time() - t0, detail["plantnet"]),
              flush=True)

    fused = sum(parts) / wsum
    detail["fused"] = round(acc(fused, ys), 4)
    detail["n"] = int(len(ys))
    detail["weights"] = {"v7": vision.FUSE_W_V7, "dino": vision.FUSE_W_DINO,
                         "pn": vision.FUSE_W_PN} if eng.plantnet is not None else {
        "v7": 1 - vision.DINO_W, "dino": vision.DINO_W}
    print("FUSED acc=%.4f" % detail["fused"], flush=True)

    out = {"split": split, "quality": vision._QUALITY, "tta": bool(vision.TTA_ON),
           "detail": detail}
    p = os.path.join(ROOT, "results", "deploy_verify_batch.json")
    old = {}
    if os.path.exists(p):
        try:
            old = json.load(open(p, encoding="utf-8"))
        except Exception:
            old = {}
    old[split + "_" + vision._QUALITY] = out
    with open(p, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=2, ensure_ascii=False)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
