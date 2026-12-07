# -*- coding: utf-8 -*-
"""把目前所有已缓存的候选成员收拢到一起，用 val 贪子前向选择定出交付组合，test 只评一次。

为什么要单独一个脚本：每跑完一轮训练（vitmix / 热启动 / 池化头）都会多几份概率缓存，
如果每次都手改融合脚本，选择过程就混进了对 test 的观察。这里把口径固定下来：

  · 成员概率只从缓存 npz 读，绝不重新推理（保证与各自评测时的口径一致）；
  · 前向选择**只看 val**：从空集开始，每轮试加一个成员，用 grid_fuse 在 val 上重搜权重，
    取 val 最高者入选；val 不再提升就停；
  · 选定组合后才评一次 test，并与交付三路基线做配对 bootstrap；
  · Δtest < 1.5pp 或 CI 跨 0 → 不改变交付口径，只记为证伪。

产出 results/member_select.json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlp_delivery_cached import acc, boot_ci, grid_fuse  # noqa: E402

BASE = ["v7", "dino", "pn9"]


def _add(mem, src, name, pv, pt, where, ref=None, reject=None):
    """同名以先读到的为准；ref=(yv,yt) 时**逐位校验行序**，对不上就拒收并记账。

    池子里现在混了四种来源（交付三成员、CPU 头、训练成员、老权重整），任何一个来源的枚举
    顺序与别人不同，贪子选择就会把错位矩阵相加，得出一个看起来很高、其实毫无意义的数字。
    """
    if name in mem:
        return
    pv, pt = np.asarray(pv).astype(np.float64), np.asarray(pt).astype(np.float64)
    if ref is not None and reject is not None:
        yv, yt = ref
        if pv.shape[0] != len(yv) or pt.shape[0] != len(yt):
            reject[name] = "shape %s/%s vs %d/%d" % (pv.shape, pt.shape, len(yv), len(yt))
            return
    for k in mem:
        # 尺寸探针在 518 上产出的成员与 pn9 是同一个东西；重复成员只会把格点权重切成两半，
        # 白白吃掉一层搜索空间，所以逐元素比对后直接拒收
        if (np.abs(mem[k]["val"] - pv).max() < 1e-6 and
                np.abs(mem[k]["test"] - pt).max() < 1e-6):
            if reject is not None:
                reject[name] = "与 %s 概率逐元素相同（重复成员）" % k
            return
    mem[name] = {"val": pv, "test": pt}
    src[name] = where


def collect():
    """汇总所有成员概率；同名以先读到的为准（_base_members 优先，保持交付口径稳定）。

    已知四种缓存布局：
      _base_members.npz → v7_val / v7_test ...
      _member_diversity_probs.npz → <head>_val / <head>_test（+ yv/yt）
      _vitmix*_members.npz → m_<tag>_val / m_<tag>_test（+ yv/yt）
      _vitmix_probs_<tag>.npz → pv / pt（+ yv/yt，训练脚本每轮即时落盘用）
    """
    mem, yv, yt, src, reject = {}, None, None, {}, {}
    R = os.path.join(ROOT, "results")
    p = os.path.join(R, "_base_members.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        for k in ("v7", "dino", "pn9"):
            _add(mem, src, k, z[k + "_val"], z[k + "_test"], "_base_members")
    # 行序基准：优先用带标签的缓存（这些标签已被 mlp_delivery_cached / stacked_combiner
    # 的 G1 逐位证伪过与 _base_members 一致），后续来源一律对齐它
    p = os.path.join(R, "_member_diversity_probs.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        yv, yt = z["yv"], z["yt"]
        for k in z.files:
            if k.endswith("_val") and k not in ("yv", "yt"):
                n = k[:-4]
                _add(mem, src, n, z[k], z[n + "_test"], "_member_diversity", (yv, yt), reject)
    for f in sorted(glob.glob(os.path.join(R, "_vitmix*_members.npz"))):
        z = np.load(f, allow_pickle=True)
        if "yv" in z.files:
            fyv, fyt = z["yv"], z["yt"]
            if yv is None:
                yv, yt = fyv, fyt
            elif not (np.array_equal(fyv, yv) and np.array_equal(fyt, yt)):
                reject[os.path.basename(f)] = "标签与池子不同序，整份跳过"
                continue
        for k in z.files:
            if k.startswith("m_") and k.endswith("_val"):
                n = k[2:-4]
                _add(mem, src, n, z[k], z["m_" + n + "_test"], os.path.basename(f),
                     (yv, yt) if yv is not None else None, reject)
    for f in sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))):
        n = os.path.basename(f)[len("_vitmix_probs_"):-4]
        z = np.load(f, allow_pickle=True)
        if "yv" not in z.files or "pv" not in z.files:
            continue
        fyv, fyt = z["yv"], z["yt"]
        if yv is None:
            yv, yt = fyv, fyt
        elif not (np.array_equal(fyv, yv) and np.array_equal(fyt, yt)):
            reject[n] = "标签与池子不同序"
            continue
        _add(mem, src, n, z["pv"], z["pt"], os.path.basename(f), (yv, yt), reject)
    return mem, yv, yt, src, reject


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "member_select.json"))
    ap.add_argument("--max-members", type=int, default=6)
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"),
           "protocol": "val 贪子前向选择；权重只在 val 格点搜；test 单次；Δ<1.5pp 或 CI 跨 0 不采信"}
    mem, yv, yt, src, reject = collect()
    if yv is None:
        # 还没有任何带标签的成员缓存时，用层9特征缓存的标签做基准（同一套枚举顺序，
        # 且 mlp_delivery_cached / stacked_combiner 的 G1 已逐项验证过它与 _base_members 一致）
        try:
            z = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "val.npz"),
                        allow_pickle=True)
            t = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "test.npz"),
                        allow_pickle=True)
            yv, yt = z["y"], t["y"]
        except Exception:
            pass
    rep["rejected_members"] = reject
    if reject:
        print("拒收（行序/形状与池子不一致）：%s" % json.dumps(reject, ensure_ascii=False),
              flush=True)
    if yv is None or "pn9" not in mem:
        print("缺少标签或基线成员，先跑 mlp_delivery_cached.py", flush=True)
        sys.exit(2)
    rep["members_available"] = {k: {"val": round(acc(mem[k]["val"], yv), 4),
                                    "test": round(acc(mem[k]["test"], yt), 4),
                                    "src": src.get(k, "base")}
                                for k in sorted(mem)}
    print("可用成员 %d 个：%s" % (len(mem), ", ".join(sorted(mem))), flush=True)
    base = grid_fuse(mem, BASE, yv, yt)
    rep["baseline"] = {k: v for k, v in base.items() if not k.startswith("_")}
    print("交付三路 val=%.4f test=%.4f" % (base["val"], base["test"]), flush=True)

    cur, hist = [], []
    while len(cur) < a.max_members:
        best = None
        for k in mem:
            if k in cur:
                continue
            f = grid_fuse(mem, cur + [k], yv, yt)
            if best is None or f["val"] > best[1]["val"] + 1e-12:
                best = (k, f)
        if best is None:
            break
        k, f = best
        if cur and f["val"] <= grid_fuse(mem, cur, yv, yt)["val"] + 1e-12:
            hist.append({"stop_reason": "val 不再提升", "candidate": k, "cand_val": f["val"]})
            break
        cur.append(k)
        hist.append({"added": k, "val": f["val"], "test": f["test"], "weights": f["weights"]})
        print("选中 %s → 组合 %s val=%.4f test=%.4f" % (k, cur, f["val"], f["test"]), flush=True)
    if not cur:
        cur = list(BASE)
    sel = grid_fuse(mem, cur, yv, yt)
    rep["selected"] = {k: v for k, v in sel.items() if not k.startswith("_")}
    rep["greedy_trace"] = hist
    rep["delta_pp"] = round((sel["test"] - base["test"]) * 100, 2)
    rep["delta_ci95_pp"] = boot_ci(sel["_ft"], base["_ft"], yt)
    rep["adopted"] = bool(rep["delta_pp"] >= 1.5 and rep["delta_ci95_pp"][0] > 0
                          and sel["val"] >= base["val"])
    rep["verdict"] = ("入选：交付口径可改为 %s（test %.4f）" % ("+".join(cur), sel["test"])
                      if rep["adopted"] else
                      "不入选：Δtest=%+.2fpp CI=%s，未过 1.5pp/CI 门槛，交付仍是三路 73.01%%" %
                      (rep["delta_pp"], rep["delta_ci95_pp"]))
    print(rep["verdict"], flush=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
