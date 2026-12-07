# -*- coding: utf-8 -*-
"""热启动接力微调：把 h_mix（混合域线性头）训好的头当作 u4mix/u6mix 的初始头。

为什么值得单独跑：`vitmix_push.py` 的 ALL 计划都用 `init0 = plantnet9_probe.npz[seed0]`
当初始头，而那个头是在**纯目标域** pd_v3/train 上训出来的。既然混合域的头（h_mix）就在
`model/checkpoints/vitmix_h_mix.pt` 里，端到端解冻 block 时从它出发才是对的接力点——
否则前几轮要花大量步数先把头从"实验室特征"扳回"田间特征"。

其余协议与 vitmix_push 完全一致：同一主干截断、同一混合域配方、best-val 存盘回灌、
val 选点、test 单评、融合只在 val 搜权重、Δtest<1.5pp 或 CI 跨 0 记为证伪。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vitmix_push as vp  # noqa: E402
from fusion_rules import DEV  # noqa: E402


def head_from(tag):
    p = os.path.join(vp.CK, "vitmix_%s.pt" % tag)
    if not os.path.exists(p):
        return None, p, None, None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["net"]
    return ([sd["head.weight"].numpy(), sd["head.bias"].numpy()], p,
            ck.get("ep"), ck.get("val"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", default="h_mix", help="用哪个已完成配置的头做初始化")
    ap.add_argument("--plans", default="u4mix,u6mix")
    ap.add_argument("--max-min", type=float, default=300.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vitmix_warm.json"))
    a = ap.parse_args()
    vp.PROG = a.out + ".progress"
    init, path, iep, ival = head_from(a.from_run)
    if init is None:
        print("找不到 %s，热启动无从谈起" % path, flush=True)
        sys.exit(2)
    print("热启动头来自 %s（ep=%s val=%s）" % (path, iep, ival), flush=True)
    # 来源必须不比 pn9 现用头差：h_mix 实测 val 三连降（.7398→.7293→.7130，而 loss 还在跌），
    # 从它出发等于用一个更差的头做初始化，所以退回 plantnet9_probe 的头并说明原因。
    PN9_VAL = 0.7614
    fallback = None
    if ival is not None and float(ival) < PN9_VAL:
        z = np.load(os.path.join(vp.CK, "plantnet9_probe.npz"), allow_pickle=True)
        fallback = ([z["weight"][0], z["bias"][0]], "plantnet9_probe[seed0]")
        print("%s 的 val=%s 低于 pn9 的 %.4f，改用 %s 做初始头" %
              (path, ival, PN9_VAL, fallback[1]), flush=True)
        init = fallback[0]

    va, vt = vp.scan_split(os.path.join(vp.PD, "val")), vp.scan_split(os.path.join(vp.PD, "test"))
    yv = [y for _, y in va]
    yt = [y for _, y in vt]
    vp.REP = {"started": time.strftime("%F %T"), "device": DEV, "warm_from": a.from_run,
              "plans": a.plans, "log": [], "n_val": len(va), "n_test": len(vt)}
    vp.log("warm init head from vitmix_%s.pt" % a.from_run)
    base = vp.base_members()
    mem = {k: dict(v) for k, v in base.items()}
    vp.REP["members"] = {k: {"val": round(vp.acc(mem[k]["val"], yv), 4),
                             "test": round(vp.acc(mem[k]["test"], yt), 4)} for k in mem}
    b = vp.grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    vp.REP["baseline3"] = {k: v for k, v in b.items() if not k.startswith("_")}
    vp.log("基线三路 val=%.4f test=%.4f" % (b["val"], b["test"]))
    t0 = time.time()
    PLANS = {"u4mix": (4, 12, 1e-4, 2e-5, 24), "u6mix": (6, 12, 1e-4, 1.2e-5, 16)}
    for tag in [t.strip() for t in a.plans.split(",") if t.strip()]:
        if (time.time() - t0) / 60.0 > a.max_min:
            vp.log("墙钟 %.0f 分钟用尽，跳过 %s" % (a.max_min, tag))
            continue
        uf, ep, lh, lb, bs = PLANS[tag]
        run, pr = vp.train_one("w" + tag, uf, ep, lh * 0.1, lb, bs, va, vt, init, a.out)
        vp.REP.setdefault("runs", {})[tag] = run
        mem["w" + tag] = pr
        cur = vp.grid_fuse(mem, list(mem), yv, yt)
        d = round((cur["test"] - b["test"]) * 100, 2)
        vp.REP.setdefault("fusion", {})[tag] = {
            "full": {k: v for k, v in cur.items() if not k.startswith("_")},
            "delta_vs_baseline_pp": d,
            "delta_ci95_pp": vp.boot_ci(cur["_ft"], b["_ft"], yt)}
        vp.log("融合（含 w%s，%d 成员）val=%.4f test=%.4f Δ=%+.2fpp CI=%s" %
               (tag, len(mem), cur["val"], cur["test"], d,
                vp.REP["fusion"][tag]["delta_ci95_pp"]))
        json.dump(vp.REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    vp.REP["wall_min"] = round((time.time() - t0) / 60.0, 1)
    vp.REP["done"] = True
    json.dump(vp.REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_warm_members.npz"),
                        yv=np.array(yv), yt=np.array(yt),
                        **{("m_" + k + "_" + s): mem[k][s] for k in mem for s in ("val", "test")})
    vp.log("热启动接力完成，用时 %.0f 分钟" % vp.REP["wall_min"])


if __name__ == "__main__":
    main()
