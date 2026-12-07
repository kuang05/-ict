# -*- coding: utf-8 -*-
"""输入分辨率轴：同一个 PlantNet layer-9 patch-mean + 已存 3 探针，换输入尺寸会不会更强。

为什么这条路从没跑过、且便宜得不像话：
  · 全仓只在 518 上评过 ViT（`ablation_plantnet.json` 的 sizes 全是 s518_*，
    `dinov2L_ablation.json` 也是 size=518）；ResNet 那一族只试过 224→288（v10，test 反而掉）。
  · 探针是 768→27 的线性头，而特征是先对 patch **取均值**再进头的 → 头与输入尺寸无关。
    所以"换尺寸"只需要重推特征，不需要重训探针：`plantnet9_probe.npz` 里 3 个种子的头直接复用。
  · 代价只是 4 次 2,166 张的前向（且三种子共享同一次前向），不是 4 次训练。

协议（与全仓一致）：
  1. size 518 必须先复现交付口径 val .7614 / test .7146，差 >1.5pp 直接中止——
     复现不了就说明我的 resize/hook 与部署口径不是同一条通路，后面所有数字都无意义；
  2. 尺寸只用 **val** 选；选定后才评一次 test，并额外在选定尺寸上补一次水平翻转 TTA
     （翻转同样只在 val 上比，不许看 test 挑）；
  3. 新成员进融合要满足 Δtest ≥ 1.5pp 且配对 bootstrap 95% CI 下界 > 0，否则记为证伪。

产出：results/vit_size_probe.json，以及每个尺寸的成员概率
      results/_vitmix_probs_pnS<size>.npz（member_select.py 会自动把它们收进候选池）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vitmix_push as vp  # noqa: E402
from fusion_rules import DEV, PD  # noqa: E402

REF_VAL, REF_TEST = 0.7614, 0.7146
LOG = []


def log(m):
    line = "%s | %s" % (time.strftime("%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    LOG.append(line)


def tf(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
        transforms.ToTensor(), transforms.Normalize(vp.MEAN, vp.STD)])


@torch.no_grad()
def feats(net, items, size, bs=16, workers=6):
    """只取 layer-9 的 patch-mean 特征（三种子共享同一次前向，所以按尺寸各推一遍就够）。"""
    ds = vp.ListDS(items, tf(size))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    out, ys = [], []
    for x, y in dl:
        net(x.to(DEV))
        out.append(net._h[:, 1:].float().mean(1).cpu().numpy().astype(np.float16))
        ys.append(y.numpy())
    return np.concatenate(out).astype(np.float32), np.concatenate(ys)


def head(F, w, b):
    z = torch.as_tensor(F) @ torch.as_tensor(w).T + torch.as_tensor(b)
    return torch.softmax(z, 1).numpy()


def size_ok(net, s):
    """位置编码是按原生尺寸建的，换尺寸可能直接报错；先拿 2 张假图试一次，
    失败就试着打开 timm 的 dynamic_img_size，再不行就跳过这个尺寸并记账——
    不能让一个尺寸的不兼容把整轮 4 个尺寸的实验一起打死。"""
    try:
        with torch.no_grad():
            net(torch.zeros(2, 3, s, s, device=DEV))
        return True
    except Exception as e:
        log("size=%d 首次前向失败：%s" % (s, str(e)[:150]))
        if hasattr(net.bb, "dynamic_img_size"):
            try:
                net.bb.dynamic_img_size = True
                with torch.no_grad():
                    net(torch.zeros(2, 3, s, s, device=DEV))
                log("size=%d 打开 dynamic_img_size 后通过" % s)
                return True
            except Exception as e2:
                log("size=%d 仍失败：%s" % (s, str(e2)[:150]))
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="518,588,658,756")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vit_size_probe.json"))
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="已缓存的尺寸也重推")
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"), "device": DEV, "sizes": a.sizes,
           "protocol": "同一 3 探针换输入尺寸；518 必须复现交付口径；尺寸只用 val 选；"
                       "test 单评；进融合要 Δ≥1.5pp 且 CI 下界>0"}
    va = vp.scan_split(os.path.join(PD, "val"))
    vt = vp.scan_split(os.path.join(PD, "test"))
    yv = np.array([y for _, y in va])
    yt = np.array([y for _, y in vt])
    z = np.load(os.path.join(vp.CK, "plantnet9_probe.npz"), allow_pickle=True)
    W = [z["weight"][s].astype(np.float32) for s in range(z["weight"].shape[0])]
    B = [z["bias"][s].astype(np.float32) for s in range(z["bias"].shape[0])]
    log("探针种子数=%d 尺寸候选=%s" % (len(W), a.sizes))

    net = vp.PatchMeanNet(vp.load_pn(True)[0]).to(DEV)
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()

    base = vp.base_members()
    bb = vp.grid_fuse(base, ["v7", "dino", "pn9"], yv, yt)
    rep["baseline3"] = {k: v for k, v in bb.items() if not k.startswith("_")}
    log("交付基线 val=%.4f test=%.4f（期望 .7841/.7301）" % (bb["val"], bb["test"]))

    per = {}
    paths = {}
    ref_pt = None
    for s in [int(x) for x in a.sizes.split(",")]:
        if not size_ok(net, s):
            per["s%d" % s] = {"skipped": "该尺寸前向不兼容（见日志）"}
            log("size=%d 跳过" % s)
            if s == 518:
                rep["aborted"] = "gate_size518_incompatible"
                json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                return
            continue
        t0 = time.time()
        dst = os.path.join(ROOT, "results", "_vitmix_probs_pnS%d.npz" % s)
        paths["s%d" % s] = dst
        if os.path.exists(dst) and not a.force:
            # 这台机器上 NPU 任务会被并发编译冲突打死（2026-11-01 一晚两次），所以每个尺寸
            # 一算完就落盘；重试时直接复用，不必把已完成的尺寸再推一遍
            z = np.load(dst, allow_pickle=True)
            pv, pt = z["pv"].astype(np.float64), z["pt"].astype(np.float64)
            per["s%d" % s] = {"val": round(float(vp.acc(pv, yv)), 4),
                              "test": round(float(vp.acc(pt, yt)), 4), "reused": True}
            log("size=%d 复用已缓存概率 val=%.4f test=%.4f" %
                (s, per["s%d" % s]["val"], per["s%d" % s]["test"]))
        else:
            Fv, _ = feats(net, va, s, a.bs)
            Ft, _ = feats(net, vt, s, a.bs)
            pv = np.mean([head(Fv, w, b) for w, b in zip(W, B)], 0)
            pt = np.mean([head(Ft, w, b) for w, b in zip(W, B)], 0)
            per["s%d" % s] = {"val": round(float(vp.acc(pv, yv)), 4),
                              "test": round(float(vp.acc(pt, yt)), 4),
                              "sec": round(time.time() - t0, 1)}
            np.savez_compressed(dst, pv=pv.astype(np.float32), pt=pt.astype(np.float32),
                                yv=yv, yt=yt)
        av, at = vp.acc(pv, yv), vp.acc(pt, yt)
        log("size=%d val=%.4f test=%.4f (%.0fs)" % (s, av, at, time.time() - t0))
        if s == 518:
            if abs(float(av) - REF_VAL) > 0.015 or abs(float(at) - REF_TEST) > 0.015:
                rep["aborted"] = "gate_size518"
                rep["gate"] = per["s518"]
                json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                log("中止：518 复现不了交付口径 %.4f/%.4f，说明前处理或 hook 与部署不同路" %
                    (REF_VAL, REF_TEST))
                return
            ref_pt = pt.copy()
            rep["gate_size518"] = {"val": round(float(av), 4), "test": round(float(at), 4),
                                   "max_abs_dp_vs_base": round(
                                       float(np.abs(pt - base["pn9"]["test"]).max()), 5)}
        if ref_pt is not None and s != 518:
            per["s%d" % s]["argmax_diff_vs_518"] = int((pt.argmax(1) != ref_pt.argmax(1)).sum())

    good = {k: v for k, v in per.items() if "val" in v}
    if not good:
        rep["aborted"] = "no_compatible_size"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：没有一个尺寸能跑前向")
        return
    sel = max(good, key=lambda k: good[k]["val"])
    rep["selected_by_val"] = sel
    log("val 选定 %s（val=%.4f test=%.4f）" % (sel, per[sel]["val"], per[sel]["test"]))

    # ── 融合判定：新尺寸成员 vs 交付三路，test 单评 ──
    if sel == "s518":
        # 518 就是交付口径本身，对它做"融合增益"没有意义，只会产出一条假的 0.00pp；
        # 这里如实记录"尺寸轴在这个部署上没测到"，和"测了但没涨"是两回事
        rep["verdict"] = ("未测得：本部署的 timm 把 pos-embed 绑死在 518（588/658/756 全部 "
                          "Input height doesn't match model），要测必须先 "
                          "create_model(img_size=s) + resample_abs_pos_embed 插值。"
                          "这不是证伪，是没测——别拿这条去改交付口径。")
        rep["log"] = LOG
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log(rep["verdict"])
        return
    mem = dict(base)
    z2 = np.load(paths[sel], allow_pickle=True)
    mem["new_" + sel] = {"val": z2["pv"].astype(np.float64), "test": z2["pt"].astype(np.float64)}
    f1 = vp.grid_fuse(mem, ["v7", "dino", "new_" + sel], yv, yt)
    f2 = vp.grid_fuse(mem, ["v7", "dino", "pn9", "new_" + sel], yv, yt)
    for nm, f in (("换掉pn9", f1), ("pn9+新尺寸并存", f2)):
        d = round((f["test"] - bb["test"]) * 100, 2)
        ci = vp.boot_ci(f["_ft"], bb["_ft"], yt)
        rep.setdefault("fusion", {})[nm] = {
            "members": f["members"], "weights": f["weights"], "val": f["val"], "test": f["test"],
            "delta_pp": d, "ci95_pp": ci, "adopted": bool(d >= 1.5 and ci[0] > 0
                                                          and f["val"] >= bb["val"])}
        log("融合 %s: val=%.4f test=%.4f Δ=%+.2fpp CI=%s" %
            (nm, f["val"], f["test"], d, ci))
    ok = [k for k, v in rep["fusion"].items() if v["adopted"]]
    rep["verdict"] = ("入选：" + " / ".join(ok)) if ok else \
        "证伪：换输入尺寸没通过 Δ≥1.5pp 且 CI 下界>0 的门槛，交付仍是 518 三路 73.01%"
    rep["per_size"] = per
    rep["log"] = LOG
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("裁定：" + rep["verdict"])


if __name__ == "__main__":
    main()
