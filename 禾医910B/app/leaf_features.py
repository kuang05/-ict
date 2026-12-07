# -*- coding: utf-8 -*-
"""叶面颜色特征（确定性，无模型）——复诊时序对比的度量基础
与 he-yi 仓库 model/features.py 同源：背景掩膜 + HSV 色度统计。
"""
import numpy as np
from PIL import Image

FEAT_KEYS = ["dark", "yellow", "rust", "mildew", "leaf_ratio", "cluster"]


def extract(img: Image.Image) -> dict:
    img224 = img.convert("RGB").resize((224, 224))
    hsv = np.asarray(img224.convert("HSV"), dtype=np.float32)
    H, S, V = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    bg = (S < 0.15) & (V > 0.82)          # 摄影棚/浅色背景
    leaf = ~bg
    area = max(int(leaf.sum()), 1)
    dark = (S < 0.40) & (V < 0.32) & leaf
    yellow = (H >= 35) & (H < 60) & (S > 0.25) & (V > 0.35) & leaf
    rust = (H >= 5) & (H < 40) & (S > 0.40) & (V > 0.20) & (V <= 0.75) & leaf
    mildew = (S < 0.15) & (V > 0.70) & leaf
    rows = np.array_split(dark.astype(np.float64), 3, axis=0)
    cells = [np.array_split(r, 3, axis=1) for r in rows]
    cluster = float(np.std([c.mean() for row in cells for c in row]))
    return {"dark_pct": round(float(dark.sum() / area) * 100, 2),
            "yellow_pct": round(float(yellow.sum() / area) * 100, 2),
            "rust_pct": round(float(rust.sum() / area) * 100, 2),
            "mildew_pct": round(float(mildew.sum() / area) * 100, 2),
            "leaf_pct": round(float(leaf.mean()) * 100, 2),
            "cluster": round(cluster, 4)}
