# -*- coding: utf-8 -*-
"""训练配方对照实验：改变"实验室 vs 田间"的数据配比，看 test 精度如何变。

诊断依据（results/model_health.json）：
  v7 在 train 上 99.17%、test 上 67.92%，泛化缺口 31.25pp，且类频次与精度几乎无关(-0.06)
  → 不是长尾问题，是模型学"实验室特征"而非"田间判别"。
  v7 配方中实验室图占 62%（pv_per_class=600 × 27 + pv_extra 22789），目标域仅 38%。

实验：扫 pd_repeat（目标域重复次数）× pv_per_class（实验室每类上限），
用同一 val 选模型、同一 test 单评，找出真正的最优配比。
"""
import argparse
import json
import os
import subprocess
import sys

CFG = [
    # (tag, pv_per_class, pd_repeat, extra)
    ("base_v7",       600, 3, True),    # 复现 v7 配方
    ("pd_x6",         600, 6, True),    # 目标域加倍
    ("pd_x10",        600, 10, True),   # 目标域 3.3 倍
    ("pv_300_pd6",    300, 6, True),    # 源域减半 + 目标域加倍
    ("pv_150_pd10",   150, 10, True),   # 源域 1/4 + 目标域 3.3 倍
    ("nopvextra_pd8", 300, 8, False),   # 去掉外部田间数据，纯 PV + pd
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="/home/ma-user/work/new/results/recipe_sweep.json")
    ap.add_argument("--only", default="", help="只跑指定 tag，逗号分隔")
    a = ap.parse_args()

    py = sys.executable
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    results = {}
    for tag, pvc, rep, extra in CFG:
        if only and tag not in only:
            continue
        ck = "/home/ma-user/work/new/model/checkpoints/sweep_%s.pth" % tag
        rec = "/home/ma-user/work/new/results/sweep_%s_record.json" % tag
        cmd = [py, "model/train_field_v3.py",
               "--pv-data", "/home/ma-user/work/data/pv/Plant_leave_diseases_dataset_without_augmentation",
               "--pd-root", "/home/ma-user/work/data/pd_v3",
               "--backbone", "resnet50", "--epochs", str(a.epochs),
               "--batch", "64", "--lr", "3e-4", "--workers", "8",
               "--pv-per-class", str(pvc), "--pd-repeat", str(rep),
               "--mix-p", "0.5", "--high-risk-weight", "1.0",
               "--out", ck, "--tag", tag]
        if extra:
            cmd += ["--extra-data", "/home/ma-user/work/data/pv_extra"]
        print("=== RUN", tag, "pvc=%d repeat=%d extra=%s ===" % (pvc, rep, extra), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = "\n".join([ln for ln in r.stdout.splitlines() if "PV27=" in ln or "done." in ln])
        best = None
        for ln in r.stdout.splitlines():
            if "done. best_PD_val=" in ln:
                try:
                    best = float(ln.split("best_PD_val=")[1].split()[0])
                except Exception:
                    pass
        results[tag] = {"config": {"pv_per_class": pvc, "pd_repeat": rep, "extra": extra},
                        "best_pd_val": best, "log_tail": tail[-400:]}
        print("   ->", tag, "best_pd_val =", best, flush=True)
        if r.returncode != 0:
            results[tag]["error"] = (r.stderr or "")[-500:]
            print("   STDERR:", (r.stderr or "")[-300:], flush=True)
        json.dump(results, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
