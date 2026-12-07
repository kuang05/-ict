#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从原始记录重算 docs/06 的「置信度阈值表」（健康误报率 / 病害召回）。

数据：docs/confidence_calibration_raw.json —— AgML corn 4188 张的逐条推理记录
（健康 1162 / 病害 3026），字段 healthy(GT健康标记) / gt / pred / conf。

口径（阈值 t）：
  - 仅当 conf >= t 才采信该预测；低于阈值视为"不明确"
  - 健康误报率 = 健康样本中被判为病害且 conf>=t 的占比
  - 病害召回   = 病害样本中预测正确且 conf>=t 的占比

用法：python scripts/recompute_gate_curve.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "docs", "confidence_calibration_raw.json")
GRID = [0.70, 0.75, 0.78, 0.80, 0.85, 0.90]


def main():
    rows = json.load(open(RAW, encoding="utf-8"))
    healthy = [r for r in rows if r["healthy"]]
    disease = [r for r in rows if not r["healthy"]]
    print("原始记录 %d 条（健康 %d / 病害 %d），来源 %s"
          % (len(rows), len(healthy), len(disease), os.path.relpath(RAW, ROOT)))
    print("%-8s %-16s %-16s" % ("阈值", "健康误报率", "病害召回"))
    for t in [0.0] + GRID:
        fp = sum(1 for r in healthy if r["pred"] != "Corn___healthy" and r["conf"] >= t) / len(healthy)
        rec = sum(1 for r in disease if r["pred"] == r["gt"] and r["conf"] >= t) / len(disease)
        print("%-8.2f %-16s %-16s" % (t, "%.1f%%" % (fp * 100), "%.1f%%" % (rec * 100)))
    print("\n注：docs/06 表中「校准/报告」为两种后处理口径，本脚本输出未后处理基准，三者相差 <1.5pp。")


if __name__ == "__main__":
    main()
