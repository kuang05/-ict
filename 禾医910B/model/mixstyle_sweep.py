# -*- coding: utf-8 -*-
"""MixStyle 强度扫描：alpha 与 p 的组合。

动机（results/model_health.json + 概率论推导）：
  原配方 MixStyle(p=0.5, alpha=0.1) 的实际有效作用率极低——
  Beta(0.1,0.1) 采样下 81.6% 的 λ 落在 <0.1 或 >0.9（近似恒等变换），
  再乘 p=0.5，真正发生风格混合的批次不到 10%。而 v7 的 train-test 泛化缺口是
  31.25pp（train 99.17% / test 67.92%），说明正则强度严重不足。

本实验在其它条件（数据配比、lr、轮数）不变的前提下，只改 MixStyle 强度。
"""
import argparse
import json
import os
import subprocess
import sys

CFG = [
    #  tag,          p,    alpha
    ("ms_p50_a10",  0.5,  0.1),    # 复现 v7 原配方
    ("ms_p50_a50",  0.5,  0.5),    # 中等
    ("ms_p80_a50",  0.8,  0.5),    # 提高触发率
    ("ms_p50_a100", 0.5,  1.0),    # 强
    ("ms_p100_a50", 1.0,  0.5),    # 必触发 + 中等 α
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="/home/ma-user/work/new/results/mixstyle_sweep.json")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    py = sys.executable
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    res = {}
    for tag, p, alpha in CFG:
        if only and tag not in only:
            continue
        ck = "/home/ma-user/work/new/model/checkpoints/ms_%s.pth" % tag
        cmd = [py, "model/train_field_v3.py",
               "--pv-data", "/home/ma-user/work/data/pv/Plant_leave_diseases_dataset_without_augmentation",
               "--pd-root", "/home/ma-user/work/data/pd_v3",
               "--backbone", "resnet50", "--epochs", str(a.epochs),
               "--batch", "64", "--lr", "3e-4", "--workers", "8",
               "--pv-per-class", "600", "--pd-repeat", "3",
               "--mix-p", str(p), "--mix-alpha", str(alpha),
               "--high-risk-weight", "1.0",
               "--extra-data", "/home/ma-user/work/data/pv_extra",
               "--out", ck, "--tag", tag]
        print("=== RUN %s (p=%.1f alpha=%.1f) ===" % (tag, p, alpha), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        best = None
        for ln in r.stdout.splitlines():
            if "done. best_PD_val=" in ln:
                try:
                    best = float(ln.split("best_PD_val=")[1].split()[0])
                except Exception:
                    pass
        res[tag] = {"p": p, "alpha": alpha, "best_pd_val": best}
        print("   ->", tag, best, flush=True)
        if r.returncode != 0:
            res[tag]["error"] = (r.stderr or "")[-400:]
        json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
