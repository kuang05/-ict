# -*- coding: utf-8 -*-
"""
统一多源语料构建器（标签空间 v2：39 + 水稻6 + 木薯5 → 50类）
==============================================================
数据源(全部本地 parquet/jsonl):
  1. PlantVillage 39类(he-yi 训练资产, 可选: 若无则跳过)
  2. AgML corn (4类, 已在 field_validation_corn)
  3. cassava balanced (5类, hf-mirror pufanyi parquet)
  4. AgML rice (6类, hf-mirror parquet)
输出:
  data/unified/train|val/<类名>/*.jpg  (ImageFolder 结构)
  data/unified/manifest.json           (来源统计/切分/哈希)
规则:
  - 每类分层 90/10 切分(种子42)
  - 来源字段写入文件名前缀(可追溯)
  - 类名统一为 KB v2.1 的 50 类规范命名
"""
import hashlib, io, json, os, sys, random

import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "unified")
random.seed(42)

# 统一标签空间 v2 (50类)
RICE = ["Rice___Bacterial_Leaf_Blight", "Rice___Brown_Spot", "Rice___healthy",
        "Rice___Leaf_Blast", "Rice___Leaf_Scald", "Rice___Sheath_Blight"]
CASSAVA = ["Cassava___Bacterial_Blight", "Cassava___Brown_Streak_Disease",
           "Cassava___Green_Mite", "Cassava___Mosaic_Disease", "Cassava___healthy"]
CLASSES_V2 = None  # 运行时: PV39(如可用) + RICE + CASSAVA

def ensure_dirs(classes):
    for split in ("train", "val"):
        for c in classes:
            os.makedirs(os.path.join(OUT, split, c), exist_ok=True)

def save_img(img_bytes, split, cls, prefix, idx):
    p = os.path.join(OUT, split, cls, f"{prefix}_{idx:06d}.jpg")
    try:
        Image.open(io.BytesIO(img_bytes)).convert("RGB").save(p, quality=90)
        return p
    except Exception:
        return None

def from_parquet(path, class_map, source, per_class_cap=None):
    """class_map: parquet label int → 统一类名"""
    t = pq.read_table(path, columns=["image", "label"])
    rows = t.to_pylist()
    by = {}
    for r in rows:
        cn = class_map.get(r["label"])
        if cn:
            by.setdefault(cn, []).append(
                r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"])
    out = []
    for cn, imgs in by.items():
        if per_class_cap:
            imgs = imgs[:per_class_cap]
        for i, b in enumerate(imgs):
            out.append((b, cn, f"{source}", i))
    return out

def main():
    manifest = {"sources": [], "splits": {}}
    items = []   # (bytes, class, prefix, idx)

    # 1) AgML corn (本地已有)
    corn_pq = os.path.join(ROOT, "data", "field_validation_corn", "train.parquet")
    if os.path.exists(corn_pq):
        cm = {0: "Corn___Northern_Leaf_Blight", 1: "Corn___Common_rust",
              2: "Corn___Cercospora_leaf_spot Gray_leaf_spot", 3: "Corn___healthy"}
        items += from_parquet(corn_pq, cm, "agml_corn")
        manifest["sources"].append({"name": "AgML corn", "n": len(items)})
        print("agml_corn:", len(items))

    # 2) cassava balanced (若已下载)
    cas_dir = os.path.join(ROOT, "data", "cassava")
    cas_files = sorted(f for f in os.listdir(cas_dir) if f.endswith(".parquet")) if os.path.isdir(cas_dir) else []
    if cas_files:
        cm = {0: "Cassava___Bacterial_Blight", 1: "Cassava___Brown_Streak_Disease",
              2: "Cassava___Green_Mite", 3: "Cassava___Mosaic_Disease", 4: "Cassava___healthy"}
        for fn in cas_files:
            items += from_parquet(os.path.join(cas_dir, fn), cm, "cassava")
        manifest["sources"].append({"name": "cassava", "n": len(items)})
        print("cassava:", len(items))

    # 2.5) cassava 原始图 (yt0609下载器输出: train_images/<类名>/*.jpg)
    cas_raw = os.path.join(ROOT, "data", "cassava_raw", "train_images")
    if os.path.isdir(cas_raw):
        n0 = len(items)
        for cls_name in os.listdir(cas_raw):
            d = os.path.join(cas_raw, cls_name)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                items.append((open(os.path.join(d, f), "rb").read(), cls_name, "cassava_raw", 0))
        manifest["sources"].append({"name": "cassava_raw", "n": len(items) - n0})
        print("cassava_raw:", len(items) - n0)

    # 2.8) cassava_kaggle (Kaggle下载, 21k张)
    cas_kag = os.path.join(ROOT, "data", "cassava_kaggle", "data")
    if os.path.isdir(cas_kag):
        n0 = len(items)
        for cls_name in os.listdir(cas_kag):
            d = os.path.join(cas_kag, cls_name)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                fp = os.path.join(d, f)
                if os.path.getsize(fp) > 0:
                    items.append((open(fp, "rb").read(), cls_name, "cassava_kag", 0))
        manifest["sources"].append({"name": "cassava_kaggle", "n": len(items) - n0})
        print("cassava_kaggle:", len(items) - n0)

    # 3) AgML rice (若已下载)
    rice_dir = os.path.join(ROOT, "data", "rice")
    rice_files = sorted(f for f in os.listdir(rice_dir) if f.endswith(".parquet")) if os.path.isdir(rice_dir) else []
    if rice_files:
        cm = {0: "Rice___Bacterial_Leaf_Blight", 1: "Rice___Brown_Spot", 2: "Rice___healthy",
              3: "Rice___Leaf_Blast", 4: "Rice___Leaf_Scald", 5: "Rice___Sheath_Blight"}
        for fn in rice_files:
            items += from_parquet(os.path.join(rice_dir, fn), cm, "agml_rice")
        manifest["sources"].append({"name": "agml_rice", "n": len(items)})
        print("agml_rice:", len(items))

    classes = sorted({c for _, c, _, _ in items})
    ensure_dirs(classes)

    # 分层 90/10
    by = {}
    for it in items:
        by.setdefault(it[1], []).append(it)
    for c, lst in by.items():
        random.shuffle(lst)
        k = max(1, int(len(lst) * 0.1))
        for split, part in (("val", lst[:k]), ("train", lst[k:])):
            for i, (b, cn, prefix, _) in enumerate([(b, c, p, j) for j, (b, c, p, _) in enumerate(part)]):
                save_img(b, split, cn, prefix, i)
        manifest["splits"][c] = {"train": len(lst) - k, "val": k}

    manifest["classes"] = classes
    manifest["total"] = len(items)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("classes:", len(classes), "| total:", len(items))
    print("saved ->", OUT)

if __name__ == "__main__":
    main()
