# -*- coding: utf-8 -*-
"""一手田间数据接入 + 独立留出集验证管线。

用途：队伍拿到一批**带确证标签的田间照片**后，一条命令完成：
  1. 目录结构校验（<root>/<作物>___<病害>/*.jpg）
  2. 与训练/测试集的**逐字节重复检查**（防止新数据其实是公开集的拷贝）
  3. 三类指标：
     A. 主口径 top1（27 类内，按模型输出直接判）
     B. 高危漏诊率（病 → 判成 healthy）—— 这是本项目最关心的方向
     C. OOD 拒识率（max_center_sim < 阈值）—— 田间新数据常触发
  4. 若 N >= 30，额外给 95% Wilson 置信区间（小样本不可只报点估计）

用法：
  准备目录：<root>/Tomato___Late_blight/IMG_001.jpg
  运行：python model/ingest_field_data.py --root /path/to/field_2026 --out results/field_eval_2026.json

要求标签名与 27 类命名一致（`Apple___Apple_scab` 这种）。若你的标签是中文，
先在同目录放一个 `label_map.json`：{"番茄晚疫病": "Tomato___Late_blight", ...}
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
from eval_v3 import CLASSES27  # noqa: E402

HIGH_RISK = {"Corn___Northern_Leaf_Blight", "Potato___Late_blight", "Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


class FieldSet(Dataset):
    def __init__(self, root, label_map):
        self.items = []
        unknown_labels = []
        for cls in sorted(os.listdir(root)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            mapped = label_map.get(cls, cls)
            if mapped not in CLASSES27:
                unknown_labels.append(cls)
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    self.items.append((os.path.join(d, f), mapped))
        self.unknown_labels = unknown_labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, c = self.items[i]
        return open(p, "rb").read(), c


def hashes_of_root(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            p = os.path.join(dirpath, f)
            try:
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                out.setdefault(h, []).append(p)
            except Exception:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="田间数据根目录（<root>/<class>/*.jpg）")
    ap.add_argument("--reference", default="",
                    help="可选：公开集根目录，用于重复检查（如 pd_v3）")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "field_eval.json"))
    ap.add_argument("--quality", default="balanced", help="fast/balanced/best")
    a = ap.parse_args()

    os.environ["HEYI_QUALITY"] = a.quality
    label_map = {}
    mp = os.path.join(a.root, "label_map.json")
    if os.path.exists(mp):
        label_map = json.load(open(mp, encoding="utf-8"))
        print("label_map:", len(label_map), "条", flush=True)

    ds = FieldSet(a.root, label_map)
    if ds.unknown_labels:
        print("⚠ 以下目录标签不在 27 类内，已跳过（请检查命名或补 label_map）：", flush=True)
        for u in ds.unknown_labels:
            print("   ", u, flush=True)
    print("有效样本:", len(ds), flush=True)
    if len(ds) == 0:
        print("无有效样本，退出"); return

    rep = {"root": a.root, "quality": a.quality, "n": len(ds),
           "skipped_labels": ds.unknown_labels}

    # 重复检查
    if a.reference and os.path.isdir(a.reference):
        ref = hashes_of_root(a.reference)
        mine = hashes_of_root(a.root)
        dup = set(ref) & set(mine)
        rep["duplicate_with_reference"] = {"n_dup": len(dup),
                                          "reference": a.reference}
        print("与参考集重复:", len(dup), flush=True)
        if dup:
            print("  ⚠ 有重复，独立验证结论会被高估", flush=True)

    import vision
    eng = vision.get_engine()

    rows = []
    for batch in DataLoader(ds, batch_size=1, shuffle=False):
        blob, cls = batch[0][0], batch[1][0]
        try:
            r = eng.predict(blob, topk=3)
        except Exception as e:
            print("  skip bad image:", e); continue
        pred = r["predictions"][0]["class_id"]
        conf = r["predictions"][0]["confidence"]
        sim = (r.get("ood") or {}).get("max_center_sim")
        rows.append({"true": cls, "pred": pred, "conf": conf,
                     "sim": sim, "unknown": bool((r.get("ood") or {}).get("unknown"))})

    n = len(rows)
    ok = sum(1 for r in rows if r["pred"] == r["true"])
    hr = [r for r in rows if r["true"] in HIGH_RISK]
    hr_ok = sum(1 for r in hr if r["pred"] == r["true"])
    hr_as_healthy = sum(1 for r in hr if r["pred"].endswith("___healthy"))
    ood = sum(1 for r in rows if r["unknown"])
    lo, hi = wilson(ok, n)

    rep.update({
        "top1": round(ok / max(n, 1), 4),
        "top1_ci95": [round(lo, 4), round(hi, 4)],
        "high_risk_n": len(hr),
        "high_risk_recall": round(hr_ok / len(hr), 4) if hr else None,
        "high_risk_missed_as_healthy": round(hr_as_healthy / len(hr), 4) if hr else None,
        "ood_flagged": ood,
        "ood_rate": round(ood / max(n, 1), 4),
        "per_class": {k: {"n": v["n"], "acc": round(v["ok"] / v["n"], 4)}
                      for k, v in _group(rows).items()},
        "rows_sample": rows[:60],
    })
    print("\n=== 一手田间独立验证 ===", flush=True)
    print("n=%d  top1=%.4f  95%%CI[%.3f, %.3f]" % (n, rep["top1"], lo, hi), flush=True)
    if hr:
        print("高危 n=%d  召回=%.4f  判成健康=%.4f" %
              (len(hr), rep["high_risk_recall"], rep["high_risk_missed_as_healthy"]),
              flush=True)
    print("OOD 标记: %d (%.1f%%)" % (ood, 100 * ood / max(n, 1)), flush=True)
    if n < 100:
        print("⚠ 样本 < 100，置信区间很宽，只能作方向性判断", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


def _group(rows):
    g = {}
    for r in rows:
        d = g.setdefault(r["true"], {"n": 0, "ok": 0})
        d["n"] += 1
        d["ok"] += int(r["pred"] == r["true"])
    return g


if __name__ == "__main__":
    main()
