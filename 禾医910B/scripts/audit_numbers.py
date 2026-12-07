#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数字一致性自审：results/*.json 权威值 vs README/docs 中的百分比声明。

用途（对应 results/EVIDENCE.md 的规则：**文档里每个识别/安全数字都必须能在 results/ 找到 JSON**）：
    python scripts/audit_numbers.py            # 人类可读报告
    python scripts/audit_numbers.py --strict   # 有未命中项时退出码 1（可挂 CI）

说明：B 段标 `???` 的项不一定是错——可能是派生值、历史消融值、或存放在嵌套数组/另一仓库；
需人工判断。本工具的价值在于**逼着每处未命中都过一眼**。
"""
import glob
import json
import os
import re
import sys

# Windows 控制台默认 GBK，脚本里的 ✅/中文会直接 UnicodeEncodeError 把审计结果吞掉
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
STRICT = "--strict" in sys.argv

# 已登记的非 results/*.json 来源（依据见 results/EVIDENCE.md §6）。
# 白名单外的未命中值会让 --strict 失败——即"新增没据的数字"会被 CI 拦下。
ALLOWED_UNBACKED = {
    2.90: "docs/06 阈值表派生值（原始记录 4188 条，scripts/recompute_gate_curve.py 重算为 3.3%）",
    3.60: "docs/06 阈值表派生值（报告口径，同上）",
    3.80: "docs/19 复诊工具演示示例输出（-3.8% 稳定），非基准指标",
    10.09: "已作废旧口径（444 张干净子集），仅历史对照，禁止引用",
    12.28: "跨仓来源：he-yi/results/evolution_history.jsonl（v3_hr 加权前基线）",
    16.60: "已废弃的 field-healthy 微调路线（docs/fieldhealthy_experiment.json）",
    28.42: "文献对标：UDA（docs/19）",
    54.24: "文献对标：少样本域适应（docs/19）",
    119.00: "NPU 算子耗时提速比（docs/15，非精度指标）",
    149.60: "NPU 算子耗时提速比（docs/15，非精度指标）",
    61.73: "docs/11 §17.6 bug 说明中的中间观测值（checkpoint 重测 test_single），"
           "非对外口径；对外基线为 ResNet50 test_tta 67.26%",
    54.42: "docs/11 §23 记录的一次**失败实现**结果：DINOv2 单块误用 layer9 patch-mean + "
           "L2 归一（非部署配方），仅用于说明「配方不一致会让对比失真」，非任何口径",
}

# 这些键按"比率"显示为百分比；其余（temperature/nll/n_test/epoch…）按原值显示
RATE_KEYS = ("top1", "top3", "miss", "recall", "review", "mrr", "ece",
             "acc", "rate", "auc", "healthy")


def fmt(k, v):
    if isinstance(v, float) and 0.0 <= v <= 1.0 and any(t in k.lower() for t in RATE_KEYS):
        return "%s=%.2f%%" % (k, v * 100)
    if isinstance(v, float):
        return "%s=%.4f" % (k, v)
    return "%s=%s" % (k, v)


def collect_numbers(obj, out):
    """递归收集所有数值（含嵌套 dict/list），用于声明比对。"""
    if isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(round(float(obj), 6))
    return out


def main():
    json_numbers = set()
    files = sorted(glob.glob(os.path.join(RES, "*.json")))
    # 训练记录/基线 meta 也在 checkpoints 下（如 PV 同分布 99.31% 在 meta_baseline.json）
    files += sorted(glob.glob(os.path.join(ROOT, "model", "checkpoints", "*.json")))
    # 部分证据 JSON 放在 docs/ 下（玉米门 binary_gate、田间跨打包验证、早期 PlantDoc 基线等）
    files += sorted(glob.glob(os.path.join(ROOT, "docs", "*.json")))
    print("=" * 74)
    print("A. 权威值来源：results/*.json + model/checkpoints/*.json + docs/*.json（%d 个文件）" % len(files))
    print("=" * 74)
    for p in files:
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception as e:
            print("  [跳过] %s (%s)" % (os.path.basename(p), e))
            continue
        collect_numbers(d, json_numbers)
        if not isinstance(d, dict):
            continue
        flat = {}
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[k] = v
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                        flat["%s.%s" % (k, k2)] = v2
        keys = [k for k in flat if any(t in k.lower() for t in RATE_KEYS)]
        if keys:
            print("  %-32s %s" % (os.path.basename(p),
                                  ", ".join(fmt(k, flat[k]) for k in keys[:7])))

    # 文档声明 → 百分比形式与小数形式都比对
    pct_space = {round(v * 100, 2) for v in json_numbers if isinstance(v, float) and 0 <= v <= 1}
    pct_space |= {round(float(v), 2) for v in json_numbers if isinstance(v, (int, float)) and 1 < v < 100}

    docs = sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")))
    docs += [os.path.join(ROOT, "README.md"), os.path.join(ROOT, "MODEL_CARD.md")]
    claims = {}
    for p in docs:
        txt = open(p, encoding="utf-8").read()
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", txt):
            val = round(float(m.group(1)), 2)
            line = txt[:m.start()].count("\n") + 1
            claims.setdefault(val, []).append((os.path.basename(p), line))

    print()
    print("=" * 74)
    print("B. 文档百分比声明 → JSON 支撑检查")
    print("=" * 74)
    unbacked = []
    for val in sorted(claims):
        if val == 100.0:
            continue
        hit = any(abs(val - a) < 0.02 for a in pct_space)
        if not hit:
            unbacked.append(val)
        tag = "OK " if hit else "???"
        locs = claims[val]
        sample = ", ".join("%s:%d" % (f, l) for f, l in locs[:3])
        more = " (+%d处)" % (len(locs) - 3) if len(locs) > 3 else ""
        print("  [%s] %7.2f%%  ← %s%s" % (tag, val, sample, more))

    print()
    print("=" * 74)
    if unbacked:
        print("未直接命中（需人工判定：派生值/历史消融/跨仓来源）：")
        for v in unbacked:
            print("   %.2f%%  (%d 处)" % (v, len(claims[v])))
        new_ones = [v for v in unbacked if v not in ALLOWED_UNBACKED]
        if new_ones:
            print("\n❌ 未登记的新数字（--strict 失败）。请补证据 JSON，或在 "
                  "scripts/audit_numbers.py 的 ALLOWED_UNBACKED 登记来源：")
            for v in new_ones:
                print("   %.2f%%  (%d 处)" % (v, len(claims[v])))
            if STRICT:
                return 1
        else:
            print("\n✅ 全部未命中项均已在 ALLOWED_UNBACKED 登记（见 results/EVIDENCE.md §6）。")
    else:
        print("全部百分比声明均可在 results/*.json 中命中。")
    print("AUDIT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
