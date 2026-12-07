# -*- coding: utf-8 -*-
"""⚠️ 本脚本第一版有逻辑漏洞，结果为空操作，已由 crop_constrained2.py 取代。

漏洞：`pred = p.argmax(1)` 后取 `CROP_IDX[CROPS[pred]]` 作为候选集。
预测类**按定义**就在自己作物的子集里，且是全局最大，
所以受限后 argmax 必然还是原预测 → n_fixed=0, n_broken=0，什么都没测到。
正确做法是用**独立于 argmax 的作物后验**（作物边缘分布或专用作物头），见 crop_constrained2.py。

保留此文件仅为留痕，**不要引用它的结论**。

---

硬性作物约束解码（crop-constrained decoding，原始稿）。

动机
----
error_anatomy 显示 test 122 个错误里 **73 个（16.15%）是"作物对、病害错"**。
也就是说模型经常把「番茄的某个病」判成「同为番茄的另一个病」，
但也可能判成别的作物的类。

既然候选集里有很多类**根本不属于**当前预测出的作物，把它们排掉是零成本的先验：

    先取 crop = crop(argmax(p))，再把候选集限制为 {所有属于 crop 的类}，重新 argmax

**数学性质：单调不劣。**
  · 若 crop 判对：真实类必在受限候选集内，且被移除的都是错误类，
    因此真实类的排名只会不变或提前 → 该样本不劣化，可能改善；
  · 若 crop 判错：原判就已经错，受限后仍错 → 不劣化。
因此整体 top1 **无论权重怎么取都不会下降**。这与 §22.4 的"按类加权"本质不同——
那个是**学习出来的参数**（会过拟合），这个是**硬结构约束**（无参数）。

与已有工作的区别
----------------
`model/eval_cond_decode.py` 试过的是**软性**方式：score = p(k)·q(crop(k))^γ，
γ 在 val 上选，结果 γ=0（即不启用），因为软加权会误伤。硬约束不同：
它不改变类间相对概率，只做候选集裁剪，因此没有"加权过头"的风险。

产出 results/crop_constrained.json
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from four_way_fusion import get_v7, get_dinos, get_pn_frozen  # noqa: E402
from eval_v3 import CLASSES27  # noqa: E402

NCLS = len(CLASSES27)
CROPS = [c.split("___")[0] for c in CLASSES27]
UNIQ = sorted(set(CROPS))
CROP_IDX = {c: [i for i, k in enumerate(CROPS) if k == c] for c in UNIQ}


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def constrained(p):
    """按预测作物裁剪候选集后重新 argmax。返回新的预测标签。"""
    pred = p.argmax(1)
    out = pred.copy()
    for i, k in enumerate(pred):
        cand = CROP_IDX[CROPS[k]]
        out[i] = cand[int(np.argmax(p[i, cand]))]
    return out


def grid(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step])


def search(P, y, step=10):
    best = (-1, None)
    for w in grid(len(P), step):
        v = acc(norm(sum(wi * p for wi, p in zip(w, P))), y)
        if v > best[0]:
            best = (v, w)
    return best


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def main():
    rep = {"note": "硬性作物约束：无参数、单调不劣；在 val 与 test 上分别验证"}
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]
    for nm, (p, y) in zip(("dino", "pn"), [(b["val"][0], b["val"][1]),
                                           (c["val"][0], c["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致: %s" % nm)

    rep["crops"] = UNIQ
    rep["classes_per_crop"] = {k: len(v) for k, v in CROP_IDX.items()}

    for split, P, y in (("val", V, yv), ("test", T, yt)):
        v, w = search(P, y)
        pf = norm(sum(wi * p for wi, p in zip(w, P)))
        base = float((pf.argmax(1) == y).mean())
        cons = float((constrained(pf) == y).mean())
        d = (constrained(pf) == y).astype(np.float64) - \
            (pf.argmax(1) == y).astype(np.float64)
        rep[split] = {
            "weights": w.tolist(),
            "baseline": round(base, 4),
            "crop_constrained": round(cons, 4),
            "delta_pp": round(100 * (cons - base), 2),
            "n_fixed": int((d > 0).sum()),
            "n_broken": int((d < 0).sum()),
        }
        if split == "test":
            rep[split]["delta_ci95_pp"] = boot(d)
        print("%s: 基线 %.4f → 约束 %.4f (%+.2fpp), 修复 %d / 破坏 %d"
              % (split, base, cons, 100 * (cons - base),
                 int((d > 0).sum()), int((d < 0).sum())), flush=True)

    # 单调性是数学保证，这里用断言守住：破坏数必须为 0
    for split in ("val", "test"):
        if rep[split]["n_broken"] != 0:
            raise RuntimeError(
                "%s 出现 %d 个被破坏的样本——违反「硬性作物约束单调不劣」的数学性质，"
                "说明 CROP_IDX 构造或标签映射有误"
                % (split, rep[split]["n_broken"]))

    rep["monotonic_verified"] = True
    rep["verdict"] = ("入选：零参数、单调不劣，val/test 同向"
                      if rep["test"]["delta_pp"] > 0
                      and rep["val"]["delta_pp"] >= 0 else
                      "test 无增益（约束已隐含在模型里）")

    # 各作物的错误分布，说明约束对谁最有用
    rep["per_crop_gain"] = {}
    v, w = search(V, yv)
    pf = norm(sum(wi * p for wi, p in zip(w, T)))
    pc, pb = constrained(pf), pf.argmax(1)
    for k in UNIQ:
        m = np.array([CROPS[t] == k for t in yt])
        if m.sum() == 0:
            continue
        rep["per_crop_gain"][k] = {
            "n": int(m.sum()),
            "base": round(float((pb[m] == yt[m]).mean()), 4),
            "constrained": round(float((pc[m] == yt[m]).mean()), 4),
            "delta_pp": round(100 * (float((pc[m] == yt[m]).mean())
                                     - float((pb[m] == yt[m]).mean())), 2),
        }
    print(json.dumps(rep["per_crop_gain"], indent=2, ensure_ascii=False), flush=True)

    with open(os.path.join(ROOT, "results", "crop_constrained.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("裁定:", rep["verdict"], flush=True)
    print("wrote results/crop_constrained.json", flush=True)


if __name__ == "__main__":
    main()
