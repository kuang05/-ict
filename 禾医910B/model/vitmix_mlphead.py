# -*- coding: utf-8 -*-
"""混合域 × MLP 头：把冻结 ViT 上的线性头换成 MLP(768→128→27)，训练集仍是混合源域。

为什么单独开这一格（而不是直接看 u4mix/u6mix）：
  · `mlp_delivery_cached` 实测（2026-11-01 05:06）：同一份 layer-9 patch-mean 特征，
    线性头 val .7544 / test .7124，**MLP128 头 val .7713 / test .7235** ——
    单路 +0.99pp val / +0.89pp test，两端同向。这仓已累计 12 次 val 涨 test 跌，
    头容量这一档是少见的"两个方向都涨"，值得当成独立成员去评。
  · 但那是**纯目标域**（pd_v3/train 6,720 张）训的头；`vitmix_push` 的 h_mix 证明过
    混合域配方（PV 600/类 + pv_extra + PD-train×3 = 53,478 张/轮）是另一条独立增益。
    "混合域 × MLP 头"这个组合没跑过，而它才是这一族的上界。
  · 与 four_way_fusion 的区别：那次是把 DINOv2-L / PlantNet-FT 当新成员，且 fusion 字段是空的；
    这里只动头容量，主干、特征定义、评测口径全部与 h_mix 逐字对齐。

协议：冻结主干 → 只训头；每轮 val 提升就全量存盘，最后回灌 best-val 权重再评 test（单次）；
val 选点，融合权重只在 val 格点搜；Δtest < 1.5pp 或配对 bootstrap CI 跨 0 → 记为证伪。

产出：results/vitmix_mlphead.json + results/_vitmix_probs_<tag>.npz（自动进 member_select 候选池）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vitmix_push as vp  # noqa: E402
from fusion_rules import DEV, PD  # noqa: E402

# lr 按今晚 h_mix 的实测下调：1e-3 下 val 三连降（.7398→.7293→.7130）而 loss 一路跌到 0.51，
# 是典型的"学过混合源域、丢掉目标域判别"的过冲；best-val 选点能挡住它，但会让后面几轮白烧，
# 所以头学习率取 3e-4、轮数收到 6（h_mix 最好的一轮就是第 1 轮）。
PLANS = {"h_mlp128": dict(hidden=128, drop=0.3, epochs=6, lr=3e-4, bs=32),
         "h_mlp256": dict(hidden=256, drop=0.4, epochs=6, lr=3e-4, bs=24)}


def make(hidden, drop):
    """替 vp.train_one 换上 MLP 头版本的 PatchMeanNet（其余配方一字不改）。"""
    class _Net(vp.PatchMeanNet):
        def __init__(self, bb, ncls=vp.NCLS, mix_p=0.0, mix_alpha=0.1):
            nn.Module.__init__(self)
            self.bb = bb
            self.head = nn.Sequential(nn.Linear(bb.embed_dim, hidden), nn.GELU(),
                                      nn.Dropout(drop), nn.Linear(hidden, ncls))
            # train_one 现在会把 --mix-p/--mix-alpha 一路传进构造器；这里必须接着，
            # 否则继承来的 forward 里 mixstyle_tokens 会拿不到属性（10:26 那次就是这样炸的）
            self.mix_p, self.mix_alpha = mix_p, mix_alpha
            self._h = None
            bb.blocks[vp.LAYER].register_forward_hook(self._save)
    return _Net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="h_mlp128")
    ap.add_argument("--max-min", type=float, default=330.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vitmix_mlphead.json"))
    a = ap.parse_args()
    vp.PROG = a.out + ".progress"
    va = vp.scan_split(os.path.join(PD, "val"))
    vt = vp.scan_split(os.path.join(PD, "test"))
    yv = [y for _, y in va]
    yt = [y for _, y in vt]
    vp.REP = {"started": time.strftime("%F %T"), "device": DEV, "plans": a.plans, "log": [],
              "protocol": "冻结 ViT layer9 patch-mean + MLP 头；混合域(PV600/类+pv_extra+PDtrain×3)；"
                          "best-val 回灌；val 选点；test 单次；融合权重只在 val 搜"}
    vp.log("device=%s val=%d test=%d" % (DEV, len(va), len(vt)))

    base = vp.base_members()
    mem = {k: dict(v) for k, v in base.items()}
    vp.REP["members"] = {k: {"val": round(vp.acc(mem[k]["val"], yv), 4),
                             "test": round(vp.acc(mem[k]["test"], yt), 4)} for k in mem}
    # G2：地基必须是交付那一套，否则后面所有 Δ 都不是同一条尺子
    REF = {"v7": 0.6903, "dino": 0.6681, "pn9": 0.7146}
    bad = [(k, round(vp.acc(mem[k]["test"], yt), 4), r)
           for k, r in REF.items() if abs(vp.acc(mem[k]["test"], yt) - r) > 0.015]
    if bad:
        vp.REP["aborted"] = "gate2_member_repro"
        vp.REP["bad"] = bad
        json.dump(vp.REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        vp.log("中止：成员没复现 %s，不在坏地基上算增益" % bad)
        return
    b = vp.grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    vp.REP["baseline3"] = {k: v for k, v in b.items() if not k.startswith("_")}
    vp.log("基线三路 val=%.4f test=%.4f" % (b["val"], b["test"]))

    t0 = time.time()
    for tag in [x.strip() for x in a.plans.split(",") if x.strip()]:
        if (time.time() - t0) / 60.0 > a.max_min:
            vp.log("墙钟 %.0f 分钟用尽，跳过 %s" % (a.max_min, tag))
            continue
        cfg = PLANS[tag]
        vp.PatchMeanNet = make(cfg["hidden"], cfg["drop"])
        run, pr = vp.train_one(tag, 0, cfg["epochs"], cfg["lr"], 0.0, cfg["bs"],
                               va, vt, None, a.out)
        vp.REP.setdefault("runs", {})[tag] = run
        mem[tag] = pr
        cur = vp.grid_fuse(mem, ["v7", "dino", "pn9", tag], yv, yt)
        repl = vp.grid_fuse(mem, ["v7", "dino", tag], yv, yt)
        for nm, f in (("加第4路", cur), ("替换pn9", repl)):
            d = round((f["test"] - b["test"]) * 100, 2)
            ci = vp.boot_ci(f["_ft"], b["_ft"], yt)
            vp.REP.setdefault("fusion", {})[nm] = {
                "members": f["members"], "weights": f["weights"], "val": f["val"],
                "test": f["test"], "delta_pp": d, "ci95_pp": ci,
                "adopted": bool(d >= 1.5 and ci[0] > 0 and f["val"] >= b["val"])}
            vp.log("融合 %s: val=%.4f test=%.4f Δ=%+.2fpp CI=%s" %
                   (nm, f["val"], f["test"], d, ci))
        json.dump(vp.REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [k for k, v in (vp.REP.get("fusion") or {}).items() if v["adopted"]]
    vp.REP["verdict"] = ("入选：" + " / ".join(ok)) if ok else \
        "证伪：混合域 MLP 头没通过 Δ≥1.5pp 且 CI 下界>0 的门槛"
    vp.REP["wall_min"] = round((time.time() - t0) / 60.0, 1)
    vp.REP["done"] = True
    json.dump(vp.REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_mlphead_members.npz"),
                        yv=np.array(yv), yt=np.array(yt),
                        **{("m_" + k + "_" + s): mem[k][s] for k in mem for s in ("val", "test")})
    vp.log("完成：" + vp.REP["verdict"])


if __name__ == "__main__":
    main()
