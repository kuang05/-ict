# -*- coding: utf-8 -*-
"""从 hf_field（HF: Saon110/bd-crop-vegetable-plant-disease-dataset，train+valid 111,165 行）
补充田间源域数据，映射到本项目 27 类，落盘前先对 pd_v3 三个划分做感知哈希去污染。

为什么还要再抽一次：pv_extra 里只有 17,691 张 hftr_*（2026-10-07 那次跑到前两个分片就没再跑，
之后 redl.sh 重下了 8 个分片却没重做抽取）。本脚本逐分片抽全，并按类限额控制体量与磁盘占用。

协议约束（与全仓一致）：
  · 只读 train-*/valid-*，绝不读 test-* 分片（v6 那 1,976 张已单独入账）；
  · 落盘前用 64 位 dHash 与 pd_v3 train/val/test 全量比对，汉明距离 ≤ 阈值一律丢弃并计数。
    PlantDoc 与本数据集都是网络采集，不去污染就等于把 test 集往训练集里搬；
  · 长边缩到 --max-side（默认 640）存 JPEG，磁盘和 DataLoader 都更省。

用法:
  python scripts/extract_hf_field.py --plan    # 只看映射与可用量，不写盘
  python scripts/extract_hf_field.py           # 实际抽取
"""
import argparse
import glob
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from eval_v3 import CLASSES27  # noqa: E402

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
ALNUM = re.compile(r"[^a-z0-9]")
# PlantDoc 把玉米两种叶斑合并成一个类，HF 侧是两个名字 → 需要显式同义词
ALIASES = {
    "Corn_Gray_Leaf_Spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_Cercospora_Leaf_Spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
}
PREFIX_OK = {"Corn___Cercospora_leaf_spot Gray_leaf_spot": "corn"}


def norm(s):
    return ALNUM.sub("", str(s).lower())


NORM27 = {norm(c): c for c in CLASSES27}


def map_name(lab):
    """HF label_name → 27 类名，映射不到返回 None；作物前缀不一致一律拒绝（防跨作物误配）。"""
    hit = NORM27.get(norm(lab))
    if hit is None:
        hit = next((v for k, v in ALIASES.items() if norm(k) == norm(lab)), None)
    if hit is None:
        return None
    p = PREFIX_OK.get(hit, str(hit).split("___")[0].lower())
    return hit if norm(lab).startswith(norm(p)) else None


def dhash(img, side=8):
    g = img.convert("L").resize((side + 1, side), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for r in range(side):
        row = r * (side + 1)
        for c in range(side):
            bits = (bits << 1) | (1 if px[row + c] > px[row + c + 1] else 0)
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


class HashIndex:
    """64 位哈希切 4 段 16 位做精确倒排：距离 ≤3 时必有一段完全相同（鸽巢），
    候选只查 4 个桶，避免对 8,886 个哈希做全表线性扫描（那样每张图要几毫秒）。"""

    def __init__(self):
        self.buckets = [defaultdict(list) for _ in range(4)]

    def add(self, h, tag):
        for b in range(4):
            self.buckets[b][(h >> (16 * b)) & 0xFFFF].append((h, tag))

    def near(self, h, max_d):
        for b in range(4):
            for hh, tag in self.buckets[b].get((h >> (16 * b)) & 0xFFFF, ()):
                if hamming(h, hh) <= max_d:
                    return tag
        return None


def build_contam_index(pd_root, max_side=640):
    idx, n = HashIndex(), 0
    for split in ("train", "val", "test"):
        root = os.path.join(pd_root, split)
        if not os.path.isdir(root):
            continue
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                try:
                    p = Image.open(os.path.join(d, f))
                    p.thumbnail((max_side, max_side))
                    idx.add(dhash(p), "%s/%s" % (split, c))
                    n += 1
                except Exception:
                    pass
    return idx, n


def scan_labels(shards):
    names, avail = Counter(), Counter()
    for f in shards:
        t = pq.ParquetFile(f)
        for rg in range(t.metadata.num_row_groups):
            ln = [str(v) for v in t.read_row_group(rg, columns=["label_name"])
                  .column("label_name").to_pylist()]
            names.update(ln)
            for v in ln:
                m = map_name(v)
                if m:
                    avail[m] += 1
        print("扫完 %s（累计可映射 %d 行）" % (os.path.basename(f), sum(avail.values())), flush=True)
    return names, avail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "hf_field"))
    ap.add_argument("--out", default=os.path.join(DATA, "hf_extra"))
    ap.add_argument("--pd", default=os.path.join(DATA, "pd_v3"))
    ap.add_argument("--cap-per-class", type=int, default=2200)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--hamming-drop", type=int, default=3)
    ap.add_argument("--plan", action="store_true", help="只统计映射与可用量，不写任何图")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "hf_extra_manifest.json"))
    a = ap.parse_args()
    shards = sorted(glob.glob(os.path.join(a.src, "train-*.parquet"))) + \
        sorted(glob.glob(os.path.join(a.src, "valid-*.parquet")))
    rep = {"src": a.src, "out": a.out, "shards": [os.path.basename(s) for s in shards],
           "cap_per_class": a.cap_per_class, "max_side": a.max_side,
           "hamming_drop": a.hamming_drop, "started": time.strftime("%F %T")}

    names, avail = scan_labels(shards)
    rep["dataset_labels"] = dict(names.most_common())
    rep["mapped_classes_available"] = dict(sorted(avail.items(), key=lambda kv: -kv[1]))
    rep["n_dataset_labels"] = len(names)
    rep["n_mapped_labels"] = len(avail)
    rep["n_rows_mapped"] = int(sum(avail.values()))
    rep["unmapped_labels"] = sorted(k for k in names if not map_name(k))
    json.dump(rep, open(a.manifest, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("n_dataset_labels", "n_mapped_labels",
                                          "n_rows_mapped", "mapped_classes_available")},
                     ensure_ascii=False, indent=1), flush=True)
    if a.plan:
        print("UNMAPPED=%s" % json.dumps(rep["unmapped_labels"], ensure_ascii=False), flush=True)
        return

    t0 = time.time()
    idx, nci = build_contam_index(a.pd)
    rep["contam_index_size"] = nci
    rep["contam_index_sec"] = round(time.time() - t0, 1)
    print("污染索引 %d 张，%.0fs" % (nci, rep["contam_index_sec"]), flush=True)

    os.makedirs(a.out, exist_ok=True)
    kept, contam, bad, seq = Counter(), Counter(), 0, 0
    t_start = time.time()
    for f in shards:
        t = pq.ParquetFile(f)
        for rg in range(t.metadata.num_row_groups):
            ln = [str(v) for v in t.read_row_group(rg, columns=["label_name"])
                  .column("label_name").to_pylist()]
            cls_of = [map_name(v) for v in ln]
            if not any(c and kept[c] < a.cap_per_class for c in cls_of):
                continue
            imgs = t.read_row_group(rg, columns=["image"]).column("image").to_pylist()
            for im, cls in zip(imgs, cls_of):
                if cls is None or kept[cls] >= a.cap_per_class:
                    continue
                try:
                    b = im["bytes"] if isinstance(im, dict) else im
                    p = Image.open(io.BytesIO(bytes(b))).convert("RGB")
                except Exception:
                    bad += 1
                    continue
                hit = idx.near(dhash(p), a.hamming_drop)
                if hit:
                    contam[hit] += 1
                    continue
                if max(p.size) > a.max_side:
                    p.thumbnail((a.max_side, a.max_side))
                d = os.path.join(a.out, cls)
                os.makedirs(d, exist_ok=True)
                p.save(os.path.join(d, "hf2_%06d.jpg" % seq), "JPEG",
                       quality=a.quality, optimize=True)
                seq += 1
                kept[cls] += 1
        rep["progress_" + os.path.basename(f)] = int(sum(kept.values()))
        rep["elapsed_min"] = round((time.time() - t_start) / 60.0, 1)
        json.dump(rep, open(a.manifest, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("%s → 累计 %d 张（%.0f 分钟）" %
              (os.path.basename(f), sum(kept.values()), rep["elapsed_min"]), flush=True)
    rep["kept_per_class"] = dict(kept)
    rep["kept_total"] = int(sum(kept.values()))
    rep["contaminated_dropped"] = int(sum(contam.values()))
    rep["contaminated_by_split"] = dict(contam)
    rep["undecodable"] = bad
    rep["free_gb_after"] = round(os.statvfs(os.path.expanduser("~")).f_bavail * 4096 / 1e9, 1)
    rep["done"] = True
    json.dump(rep, open(a.manifest, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("HF_EXTRA_DONE total=%d contam=%d bad=%d free=%sGB" %
          (rep["kept_total"], rep["contaminated_dropped"], bad, rep["free_gb_after"]), flush=True)


if __name__ == "__main__":
    main()
