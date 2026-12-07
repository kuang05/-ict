# -*- coding: utf-8 -*-
"""把"要多少张田间图才说得清 1.5pp"算成一个可以引用的数字。

`population_gap.json` 刚测出来：8,886 张的 CV 里 95% 是 train+val，它们在交付精度上比
官方 test 那 452 张高 ~4.8pp（同协议），折内还多训了 ~1,371 张 val（再 +5.5pp）。
所以 **CV 的 ±1.1pp 功效不属于 test 那个人群**——我们其实**没有任何一个"既难又有功效"的评测集**。
这不是靠再抠一次模型能解决的，是样本量问题。于是直接算清楚要多少张。

口径：配对二分类（McNemar 精确检验）的样本量。用实测的不一致率与效应量做蒙特卡洛：
  · 不一致率 f = (b+c)/n 从已落盘的结果里取（官方 452 张最强候选 b11/c5 → f≈3.5%；
    CV 上换头效应 b406/c172 → f≈6.5%）；
  · 真效应 δ 取判据的 1.5pp，以及 CV 实测的 2.63pp 两种；
  · 双侧 α=0.05、目标功效 0.80，模拟 4,000 次，给出功效曲线与最小 n。

产出 results/power_required.json（这个数是要给"下一步该采多少照片"用的，不是给模型用的）
"""
import io
import json
import os
import time
from math import ceil

import numpy as np
from scipy.stats import binomtest

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ALPHA = 0.05
TARGET_POWER = 0.80
SIMS = 3000


def mcnemar_p(b, c):
    """精确二项检验（scipy），与 comb 累加的闭式一致；n 上千时只有这条路走得动。"""
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def analytic_n(delta, f, za=1.959964, zb=0.8416):
    """配对比例样本量（McNemar 标准式）：n = ((za*sqrt(fd) + zb*sqrt(fd - d^2))^2)/d^2。"""
    return ceil(((za * np.sqrt(f) + zb * np.sqrt(max(f - delta * delta, 1e-12))) ** 2) / (delta * delta))


def power_at(n, delta, f, rng, sims=SIMS):
    """f = 不一致率（b+c 的比例），delta = 真准确率差（候选−参照）。"""
    p10 = (f + delta) / 2.0      # 参照错、候选对
    p01 = (f - delta) / 2.0      # 参照对、候选错
    if p01 < 0 or p10 > 1:
        return None
    b = rng.binomial(n, p10, sims)
    c = rng.binomial(n, p01, sims)
    rej = 0
    for bi, ci in zip(b, c):
        if mcnemar_p(int(bi), int(ci)) < ALPHA:
            rej += 1
    return round(rej / float(sims), 3)


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261101)
    scen = [("官方判据 δ=1.5pp @ 实测不一致率 3.5%", 0.015, 0.0354),
            ("CV 实测换头 δ=2.63pp @ 不一致率 6.5%", 0.0263, 0.0650),
            ("乐观：δ=1.5pp @ 不一致率 6.5%", 0.015, 0.0650)]
    grid = [452, 800, 1500, 3000, 6000]
    rep = {"started": time.strftime("%F %T"),
           "protocol": "配对 McNemar 精确检验的蒙特卡洛功效；α=0.05 双侧、目标功效 0.80；"
                       "不一致率取自已落盘的 b/c，不假设独立两样本",
           "observed": {"official_452_best_candidate": {"b": 11, "c": 5, "frac_disc": 0.0354,
                                                        "delta_pp": 1.33},
                        "cv_8886_head_swap": {"b": 406, "c": 172, "frac_disc": 0.0650,
                                              "delta_pp": 2.63}},
           "scenarios": []}
    for nm, d, f in scen:
        curve = {}
        for n in grid:
            curve[n] = power_at(n, d, f, rng)
        na = analytic_n(d, f)                       # 解析解
        curve[na] = power_at(na, d, f, rng)         # 用模拟验证解析解（应当≈0.80）
        need = next((k for k in sorted(curve) if (curve[k] or 0) >= TARGET_POWER), None)
        print("%-40s 解析 n=%d 该点模拟功效=%s｜452 张的功效=%s" % (
            nm, na, curve[na], curve[452]), flush=True)
        rep["scenarios"].append({"name": nm, "delta_pp": round(100 * d, 2), "frac_disc": f,
                                 "analytic_n_for_power_0.8": na,
                                 "simulated_power_at_analytic_n": curve[na],
                                 "simulated_power_at_452": curve[452],
                                 "power_by_n": curve})
        assert curve[na] is not None and 0.62 <= curve[na] <= 0.95, (nm, curve[na])
    cur452 = rep["scenarios"][0]["power_by_n"][452]
    rep["verdict"] = (
        "现在这张 452 张的官方 test，确认 1.5pp 的功效只有 **%s**（判据要的显著性大概率拿不到，"
        "这不是模型的问题）；要把 1.5pp 说清楚需要约 **%s 张**同人群（田间难人群）的标注图"
        "（该点模拟功效 %s，与解析式一致），若只想要 CV 上那种 +2.6pp 量级的效应被确认，"
        "约 **%s** 张（模拟功效 %s）。"
        "→ 结论从'再优化模型'改成'**按这个数量级补评测集**'；在此之前任何 <1.5pp 的提升都不可确认，"
        "这条要写进交付文档的功效边界里。" % (
            cur452, rep["scenarios"][0]["analytic_n_for_power_0.8"],
            rep["scenarios"][0]["simulated_power_at_analytic_n"],
            rep["scenarios"][1]["analytic_n_for_power_0.8"],
            rep["scenarios"][1]["simulated_power_at_analytic_n"]))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(os.path.join(R, "power_required.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
