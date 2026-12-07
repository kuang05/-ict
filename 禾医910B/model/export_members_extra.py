# -*- coding: utf-8 -*-
"""把仓库里**已经存在但从没缓存过概率**的 27 类权重导成成员概率，喂给 member_select。

为什么这是今晚最便宜的一步：交付池只有 v7/dino/pn9 三个成员，而 `model/checkpoints/` 里
躺着 best_v3 / best_v3_hr / best_v11(R101) / best_v7c(无泄漏重训) —— 都是 27 类、都能直接用
`cross_arch_ensemble.probs_of` 的 TTA(224,288)×翻转 口径出概率。历史上 v7+v11 这对跨架构
组合就带过 +1.10pp（`cross_arch_ensemble.json`），但它们从没和 DINOv2/PlantNet 放进同一个池子
被**同一次** val 贪子选择评过。每个成员约 2,166 张 ×4 视图，几分钟一张，不用训练。

三道对齐闸门（缺一个就不许进池）：
  G1 v7 复现：同一套代码重算 v7 必须落在 val .6925 / test .6903（±1.5pp）——
     这同时证明 `CropSet` 的枚举顺序与 `_base_members` 用的 `scan_split` 顺序一致；
  G2 标签逐位一致：每个 ckpt 返回的 y 必须与 `scan_split` 得到的 yv/yt 完全相等，
     否则概率行序与池子里其他人不同，融合就是拿错位矩阵相加；
  G3 类空间必须是 27：crop_router / rice6 / corn_gate 这些输出空间不同的权重一律跳过。

产出：results/_vitmix_probs_<tag>.npz（pv/pt/yv/yt），member_select.py 会自动收进候选池。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

try:
    import torch_npu  # noqa: E402,F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cross_arch_ensemble as cae  # noqa: E402
import vitmix_push as vp  # noqa: E402
from fusion_rules import PD  # noqa: E402
from cross_arch_ensemble import acc_of  # noqa: E402

CK = os.path.join(ROOT, "model", "checkpoints")
REF_V7 = (0.6925, 0.6903)


def probs_tta(net, root, dev, say, what):
    """与 cross_arch_ensemble.probs_of 完全同样的 TTA(224,288)×翻转，只是拆成 4 次调用，
    好让每一步都有进度输出——今晚已经吃过两次亏：35 分钟不吭声，从外面根本分不清
    是在算、还是在昇腾 teardown 上挂死。平均方式与原函数一致（4 个视图求均值）。"""
    ps, yv = [], None
    for s in (224, 288):
        for fl in (False, True):
            p, yy = cae.probs_of(net, root, dev, sizes=(s,), flips=(fl,))
            ps.append(p); yv = yy
            say("  %s 视图 %d%s 完成（累计 acc=%.4f）" %
                (what, s, "+flip" if fl else "", acc_of(p, yy)))
    return np.mean(ps, 0), yv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", default="v3_hr,v11,v7c",
                    help="逗号分隔，取自内置表；只导 27 类且文件存在的。v3 默认不在内：它与 v7 同骨干同配方，误差相关性高、对池子没增量")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "export_members.json"))
    ap.add_argument("--force", action="store_true", help="已缓存的成员也重算")
    a = ap.parse_args()
    TABLE = {"v3": "best_v3.pth", "v3_hr": "best_v3_hr.pth", "v11": "best_v11.pth",
             "v7c": "best_v7c.pth", "v3_port": "best_v3_portable.pt",
             "v7_port": "best_v7_portable.pt", "v11_port": "best_v11_portable.pt",
             "base_r50": "baseline_resnet50.pth", "base_mnv2": "baseline_mobilenet_v2.pth",
             "base_effb0": "baseline_efficientnet_b0.pth"}
    dev = "npu" if torch.npu.is_available() else "cpu"
    va, vt = vp.scan_split(os.path.join(PD, "val")), vp.scan_split(os.path.join(PD, "test"))
    yv = np.array([y for _, y in va])
    yt = np.array([y for _, y in vt])
    rep = {"started": time.strftime("%F %T"), "device": dev,
           "protocol": "TTA(224,288)×翻转，与交付 v7 成员同口径；导出后由 member_select "
                       "在 val 上贪子选择、test 单评", "log": []}

    def say(m):
        line = "%s | %s" % (time.strftime("%m-%d %H:%M:%S"), m)
        print(line, flush=True)
        rep["log"].append(line)
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ── G1：用 v7 校准前处理与枚举顺序 ──
    gate = os.path.join(CK, "best_v7.pth")
    net = cae.load(gate, dev)
    if net is None:
        say("中止：连 best_v7 都加载不了，环境或权重坏了")
        rep["aborted"] = "gate_v7_load"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    pv, yv2 = probs_tta(net, os.path.join(PD, "val"), dev, say, "v7 val")
    pt, yt2 = probs_tta(net, os.path.join(PD, "test"), dev, say, "v7 test")
    av, at = float((pv.argmax(1) == yv).mean()), float((pt.argmax(1) == yt).mean())
    rep["gate_v7"] = {"val": round(av, 4), "test": round(at, 4), "ref": list(REF_V7),
                      "labels_match": bool((yv2 == yv).all() and (yt2 == yt).all())}
    say("G1 v7 复现 val=%.4f test=%.4f（参考 %.4f/%.4f）标签逐位一致=%s" %
        (av, at, REF_V7[0], REF_V7[1], rep["gate_v7"]["labels_match"]))
    del net
    if dev == "npu":
        torch.npu.empty_cache()
    if abs(av - REF_V7[0]) > 0.015 or abs(at - REF_V7[1]) > 0.015 or \
       not rep["gate_v7"]["labels_match"]:
        rep["aborted"] = "gate_v7"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        say("中止：v7 没复现或行序不一致，导出来的概率不能和池子里其他人相加")
        return

    for name in [x.strip() for x in a.members.split(",") if x.strip()]:
        fn = TABLE.get(name)
        if not fn:
            say("跳过 %s：不在内置表里" % name)
            continue
        path = os.path.join(CK, fn)
        dst = os.path.join(ROOT, "results", "_vitmix_probs_%s.npz" % name)
        if os.path.exists(dst) and not a.force:
            say("跳过 %s：概率已缓存" % name)
            continue
        if not os.path.exists(path):
            say("跳过 %s：缺权重 %s" % (name, fn))
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ncls = len(ck.get("classes") or [])
        if ncls != 27:  # G3
            say("跳过 %s：输出空间是 %d 类不是 27 类" % (name, ncls))
            continue
        net = cae.load(path, dev)
        if net is None:
            say("跳过 %s：加载时缺键（骨干或 MixStyle 包裹对不上）" % name)
            continue
        t0 = time.time()
        pv, yv3 = probs_tta(net, os.path.join(PD, "val"), dev, say, name + " val")
        pt, yt3 = probs_tta(net, os.path.join(PD, "test"), dev, say, name + " test")
        del net
        if dev == "npu":
            torch.npu.empty_cache()
        if not ((yv3 == yv).all() and (yt3 == yt).all()):
            say("跳过 %s：标签行序与池子不一致，不进池" % name)
            continue
        np.savez_compressed(dst, pv=pv.astype(np.float32), pt=pt.astype(np.float32),
                            yv=yv, yt=yt)
        av2, at2 = float((pv.argmax(1) == yv).mean()), float((pt.argmax(1) == yt).mean())
        rep.setdefault("exported", {})[name] = {"val": round(av2, 4), "test": round(at2, 4),
                                                "sec": round(time.time() - t0, 1)}
        say("导出 %-8s val=%.4f test=%.4f (%.0fs) → %s" %
            (name, av2, at2, time.time() - t0, os.path.basename(dst)))
    rep["done"] = True
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say("导出完成，共 %d 个新成员进池" % len(rep.get("exported", {})))


if __name__ == "__main__":
    main()
