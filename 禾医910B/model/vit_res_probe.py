# -*- coding: utf-8 -*-
"""把"输入分辨率"这条轴**真正测一遍**——`vit_size_probe.py` 的结论是"未测得"，不是证伪。

为什么要测（以及为什么以前测不了）：
  · 本部署的 timm 主干 pos-embed 绑死 518（588/658/756 全部 `Input height doesn't match model`），
    所以那一步只是"跑不起来"，根本没得到答案；
  · 病斑是小目标纹理判别，PlantDoc 又是 1536×2048 的原图裁叶——**提高输入分辨率是少数
    不需要新数据、不需要新成员、且完全没被排除的方向**（融合侧已经证伪 13 次了）；
  · 关键优势：现成的 pn9 探针头是 768→27 的线性头，**与输入尺寸无关**，
    所以只要把 pos-embed 重采样到新尺寸，就能"零重训"地量出分辨率对成员精度的真实影响。

做法：
  1. 用 `create_model(img_size=S)` 建壳（拿到正确 shape 的 pos_embed 占位），
     权重里**剔除 pos_embed** 后 strict=False 灌入，再对原 1369 token 的位置编码做
     面积插值（含 cls 前缀不参与插值）；
  2. 518 是"不该有任何改变"的对照组 → 必须与缓存的 pn9 成员概率 **max|Δp| ≈ 0** 且
     test=0.7146 复现，否则整套结果作废（防插值/rope 静默错位）；
  3. 每个尺寸只评 val(1714)/test(452) 各一次，概率落盘给 `member_select.py` 复用。

诚实边界：val<0.55 一律标 "broken_suspect"（当成接线问题，不当成实验结论）。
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

CK = os.path.join(ROOT, "model", "checkpoints")
SIZE0, LAYER, NCLS = 518, 9, len(CLASSES27)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
C2I = {c: i for i, c in enumerate(CLASSES27)}
LOG = []


def log(m):
    line = "%s | %s" % (time.strftime("%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    LOG.append(line)


class Raw(Dataset):
    def __init__(self, root):
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in C2I:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), C2I[c]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            return Image.open(p).convert("RGB"), y
        except Exception:
            return Image.new("RGB", (1024, 1024)), y


def mkcollate(size):
    tf = transforms.Compose([transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def col(batch):
        return torch.stack([tf(im) for im, _ in batch]), [y for _, y in batch]
    return col


def resample_pos(pe, new_side, num_prefix=0):
    """面积插值到 new_side²。num_prefix 由权重自身推出来：本仓的 DINOv2-reg4 权重
    pos_embed 是**纯 patch**（1369=37²，没有 cls 前缀）。按固定前缀去切会在非 518
    尺寸上直接 reshape 越界，所以这里让布局假设被断言检查而不是猜。"""
    head, patches = pe[:, :num_prefix], pe[:, num_prefix:]
    n = patches.shape[1]
    old = int(round(n ** 0.5))
    if old * old != n:
        raise ValueError("pos_embed 长度 %d 不是 整平方+前缀%d，布局假设不成立" % (n, num_prefix))
    if old == new_side:
        return pe
    d = patches.shape[-1]
    img = patches.reshape(1, old, old, d).permute(0, 3, 1, 2)
    img = torch.nn.functional.interpolate(img.float(), size=(new_side, new_side),
                                          mode="bicubic", align_corners=False)
    img = img.permute(0, 2, 3, 1).reshape(1, new_side * new_side, d)
    return torch.cat([head, img.to(pe.dtype)], 1) if num_prefix else img.to(pe.dtype)


def build(size):
    """在指定输入尺寸下装配 PlantNet 主干（pos_embed 重采样，其余权重原样）。"""
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    arch = cfg["architecture"]
    sd = load_file(os.path.join(ROOT, "models", "plantnet", "model.safetensors"))
    patch = 14  # 真正的值下面从 bb.patch_embed 里取
    bb = timm.create_model(arch, pretrained=False, img_size=size, num_classes=0)
    ps = getattr(bb, "patch_embed", None)
    if ps is not None:
        patch = int(getattr(ps, "patch_size", 14) if not isinstance(getattr(ps, "patch_size", 14), tuple)
                    else ps.patch_size[0])
    new_side = size // patch
    body = {k: v for k, v in sd.items() if k != "pos_embed"}
    missing = bb.load_state_dict(body, strict=False)
    if getattr(missing, "missing_keys", None):
        mk = [m for m in missing.missing_keys if not m.startswith(("head", "fc", "pos_embed"))]
        if mk:
            log("WARN size=%d 缺键 %d（示例 %s）" % (size, len(mk), mk[:3]))
    if "pos_embed" in sd and hasattr(bb, "pos_embed"):
        src = torch.as_tensor(sd["pos_embed"])
        side0 = int(round(src.shape[1] ** 0.5))
        npre = src.shape[1] - side0 * side0   # 0 = 权重里的 pos_embed 是纯 patch 布局
        bb.pos_embed.data = resample_pos(src, new_side, npre)
        log("size=%d patch=%d pos_embed %s → %s（推出前缀token=%d, 原网格=%d²）" %
            (size, patch, tuple(src.shape), tuple(bb.pos_embed.shape), npre, side0))
    bb.eval().to(DEV)
    return bb, patch


@torch.no_grad()
def member_probs(bb, items, size, bs):
    """复现 pn9 成员口径：第 LAYER 层 patch-mean → 3 个线性探针各自 softmax 后平均。"""
    z = np.load(os.path.join(CK, "plantnet9_probe.npz"), allow_pickle=True)
    W = torch.as_tensor(z["weight"], dtype=torch.float32, device=DEV)
    B = torch.as_tensor(z["bias"], dtype=torch.float32, device=DEV)
    store = {}

    def hk(m, i, o):
        store["h"] = o
    bi = min(LAYER, len(bb.blocks) - 1)
    hd = bb.blocks[bi].register_forward_hook(hk)
    dl = DataLoader(Raw(items), batch_size=bs, shuffle=False, num_workers=8,
                    collate_fn=mkcollate(size))
    out, ys = [], []
    try:
        for x, y in dl:
            store.clear()
            bb(x.to(DEV))
            t = store["h"][:, 1:].float().mean(1)
            per = [torch.softmax(t @ W[i].T + B[i], 1).cpu().numpy() for i in range(W.shape[0])]
            out.append(np.mean(per, 0))
            ys.append(np.asarray(y))
    finally:
        hd.remove()
    return np.concatenate(out), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="518,630,756")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vit_res_probe.json"))
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEV,
           "protocol": "pn9 探针头（尺寸无关）+ pos_embed 面积插值；只换输入分辨率，零重训；"
                       "518 为对照必须复现 test=0.7146", "per_size": {}}
    va, vt = os.path.join(PD, "val"), os.path.join(PD, "test")
    ref = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)

    ctrl_bb, _ = build(518)
    pv0, yv0 = member_probs(ctrl_bb, va, 518, a.bs)
    pt0, yte0 = member_probs(ctrl_bb, vt, 518, a.bs)
    dv = float(np.abs(pv0 - ref["pn9_val"]).max())
    dt = float(np.abs(pt0 - ref["pn9_test"]).max())
    rep["control_518"] = {"max_abs_dp_val": round(dv, 5), "max_abs_dp_test": round(dt, 5),
                          "test_acc": round(float((pt0.argmax(1) == yte0).mean()), 4)}
    log("对照 518: max|Δp| val=%.5f test=%.5f acc=%.4f（要求 ≈0 且 0.7146）" %
        (dv, dt, rep["control_518"]["test_acc"]))
    del ctrl_bb
    if DEV == "npu":
        torch.npu.empty_cache()
    if dt > 0.01:
        rep["aborted"] = "control_518_mismatch"
        rep["log"] = LOG
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：连 518 都没复现，插值/装配路径有错，后面的尺寸数字全部不可用")
        return

    for s in [int(x) for x in a.sizes.split(",") if int(x) != 518]:
        t0 = time.time()
        try:
            bb, patch = build(s)
            pv, yv = member_probs(bb, va, s, max(2, a.bs // 2))
            pt, yt = member_probs(bb, vt, s, max(2, a.bs // 2))
            av, at = float((pv.argmax(1) == yv).mean()), float((pt.argmax(1) == yt).mean())
            rep["per_size"]["s%d" % s] = {"val": round(av, 4), "test": round(at, 4),
                                          "patch": patch, "sec": int(time.time() - t0),
                                          "argmax_diff_vs_518": int((pt.argmax(1) != pt0.argmax(1)).sum())}
            np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_probs_res%d.npz" % s),
                                pv=pv, pt=pt, yv=yv, yt=yt)
            log("size=%d val=%.4f test=%.4f（相对 518 test %+.2fpp）与518判定不同的样本=%d 张 (%ds)" %
                (s, av, at, (at - rep["control_518"]["test_acc"]) * 100,
                 rep["per_size"]["s%d" % s]["argmax_diff_vs_518"], time.time() - t0))
            if av < 0.55:
                rep["per_size"]["s%d" % s]["flag"] = "broken_suspect"
                log("  ⚠ val<0.55：判为接线问题（rope/插值），不作为实验结论")
            del bb
        except Exception as e:
            rep["per_size"]["s%d" % s] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
            log("size=%d 失败：%s" % (s, str(e)[:160]))
        if DEV == "npu":
            torch.npu.empty_cache()
        rep["log"] = LOG
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    best = max(((k, v) for k, v in rep["per_size"].items() if "test" in v),
               key=lambda kv: kv[1]["val"], default=(None, None))
    rep["selected_by_val"] = best[0]
    base_t = rep["control_518"]["test_acc"]
    if best[1]:
        d = round((best[1]["test"] - base_t) * 100, 2)
        rep["delta_test_pp"] = d
        rep["verdict"] = ("分辨率轴有效：val 选出 %s，test %+.2fpp（仍需过 Δ≥1.5pp/CI 门槛才算数）"
                          % (best[0], d) if abs(d) >= 1.5 else
                          "分辨率轴测到了但没涨：val 选出 %s，test %+.2fpp（<1.5pp，不改变交付口径）" % (best[0], d))
    else:
        rep["verdict"] = "所有非 518 尺寸都跑不起来——插值路径仍不通"
    rep["log"] = LOG
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(rep["verdict"])


if __name__ == "__main__":
    main()
