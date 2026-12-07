# -*- coding: utf-8 -*-
"""探测 ~/work/data/hf_field 的 parquet：类空间、样本量、图像尺寸，判断能否映射到 27 类。

只做轻量读取（pyarrow 元数据 + 单个 row group），因为云端节点正在跑训练且 overlay 只剩 ~11G。
用法: python scripts/probe_hf_field.py [--parquet DIR] [--out results/hf_field_probe.json]
"""
import argparse
import glob
import io
import json
import os
import time
from collections import Counter

import pyarrow.parquet as pq

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
CLS27 = [
    "Corn___Common_Rust", "Corn___Cercospora_Leaf_Spot", "Corn___Gray_Leaf_Spot", "Corn___Healthy",
    "Corn___Northern_Leaf_Blight", "Rice___Bacterial_Leaf_Scald", "Rice___Brown_Spot", "Rice___Healthy",
    "Rice___Leaf_Blast", "Rice___Nutritional_Feeding", "Rice___Sheath_Blight", "Rice___Tungro",
    "Tomato___Bacterial_Spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Healthy",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_Wides_Spot",
    "Tomato___Target_Spot", "Tomato___Yellow_Leaf_Curl_Virus", "Tomato___Mosaic_Virus",
    "Apple___scab", "Apple___Black_Rot", "Apple___Cedar_apple_rust", "Grape___Black_Rot",
    "Grape___Esca_(Black_Measles)",
]
C2I = {c: i for i, c in enumerate(CLS27)}


def norm(s):
    return str(s).replace("___", " ").replace("_", " ").replace("-", " ").strip().lower()


NORM27 = {norm(c): c for c in CLS27}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=os.path.join(DATA, "hf_field"))
    ap.add_argument("--out", default="results/hf_field_probe.json")
    ap.add_argument("--no-images", action="store_true", help="跳过图像解码统计")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parquet, "*.parquet")))
    rep = {"parquet_dir": a.parquet, "n_files": len(files),
           "free_gb": round(os.statvfs("/home/ma-user").f_bavail * 4096 / 1e9, 1)}
    if not files:
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(rep, ensure_ascii=False))
        return

    pf0 = pq.ParquetFile(files[0])
    rep["columns"] = [f.name for f in pf0.schema]
    rep["dtypes"] = {f.name: str(f.physical_type) for f in pf0.schema}
    rep["row_groups_file0"] = pf0.metadata.num_row_groups
    rep["rows_file0"] = pf0.metadata.num_rows
    label_col = None
    for cand in ("labels", "label", "class", "crop", "disease", "category"):
        if cand in rep["columns"]:
            label_col = cand
            break
    rep["label_col"] = label_col
    img_col = None
    for cand in ("image", "img", "image_png", "photo"):
        if cand in rep["columns"]:
            img_col = cand
            break
    rep["img_col"] = img_col
    if label_col is None:
        rep["error"] = "no label column"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(rep, ensure_ascii=False))
        return

    tot, per_shard, rg_per_file = Counter(), {}, {}
    for f in files:
        t = pq.ParquetFile(f)
        c = 0
        for rg in range(t.metadata.num_row_groups):
            tbl = t.read_row_group(rg, columns=[label_col])
            col = tbl.column(label_col)
            vals = [str(v) for v in col.to_pylist()]
            tot.update(vals)
            c += len(vals)
        per_shard[os.path.basename(f)] = c
        rg_per_file[os.path.basename(f)] = t.metadata.num_row_groups
    rep["total_rows"] = int(sum(tot.values()))
    rep["n_distinct_labels"] = len(tot)
    rep["label_counts_all"] = dict(sorted(tot.items(), key=lambda kv: -kv[1]))
    rep["rows_per_shard"] = per_shard

    rep["exact_match_27"] = {k: int(v) for k, v in tot.items() if k in C2I}
    alias = {}
    for k, v in tot.items():
        m = NORM27.get(norm(k))
        if m and k not in C2I:
            alias.setdefault(m, []).append([k, int(v)])
    rep["alias_match_27"] = alias
    rep["crop_prefix_counts"] = {}
    for k, v in tot.items():
        p = str(k).split("___")[0].split("_")[0].strip().lower()
        rep["crop_prefix_counts"][p] = rep["crop_prefix_counts"].get(p, 0) + int(v)

    if img_col and not a.no_images:
        from PIL import Image
        sizes, fmts, n = [], Counter(), 0
        t0 = time.time()
        for f in files:
            t = pq.ParquetFile(f)
            tbl = t.read_row_group(0, columns=[img_col])
            for v in tbl.column(img_col).to_pylist():
                try:
                    b = v["bytes"] if isinstance(v, dict) and "bytes" in v else v
                    im = Image.open(io.BytesIO(bytes(b)))
                    sizes.append([im.width, im.height])
                    fmts[str(im.format)] += 1
                    n += 1
                except Exception as e:
                    fmts["ERR:" + type(e).__name__] += 1
            if time.time() - t0 > 120:
                break
        if sizes:
            w = sorted(s[0] for s in sizes)
            h = sorted(s[1] for s in sizes)
            rep["images_decoded"] = n
            rep["image_formats"] = dict(fmts)
            rep["sec_decoded"] = round(time.time() - t0, 1)
            rep["wh_p50"] = [w[len(w) // 2], h[len(h) // 2]]
            rep["wh_p10"] = [w[len(w) // 10], h[len(h) // 10]]
            rep["wh_max"] = [w[-1], h[-1]]
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    slim = {k: v for k, v in rep.items() if k not in ("label_counts_all",)}
    print(json.dumps(slim, ensure_ascii=False, indent=1), flush=True)
    print("TOP=%s" % json.dumps(dict(list(rep["label_counts_all"].items())[:50]),
                                ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
