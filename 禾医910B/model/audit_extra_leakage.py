# -*- coding: utf-8 -*-
"""审计"源域补充数据"是否与 PlantDoc 评测集重复——这是对 73.01% 交付口径最致命的隐含假设。

背景：`data/pv_extra`（18,547 张）是从 HF `Saon110/bd-crop-vegetable-plant-disease-dataset`
抽取的田间图，和 PlantDoc 同源领域、类名重叠。`split_leakage_audit.json` 只审过
pd_v3 自己的 train/val/test 三方求交，**从没审过 pv_extra / pv 对 pd_v3 test 的重复**。
若源域里混进了 test 图的原始版或近似重编码版，新成员的 test 精度就是被污染的，
而且基线（纯 PlantDoc train）不受影响 → 增益会被整体夸大。

两级判据（都跑）：
  · L1 精确字节：SHA256 全等；
  · L2 感知近似：16×16 灰度 dHash（256bit），Hamming 距离 ≤ 阈值即候选，
    再逐对输出 0-128 归一化距离分布，便于人工判"同图重编码"还是"同类不同图"。

只读、只写 results/extra_leakage_audit.json；CPU 跑（不占 910B）。
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
PD = os.path.join(DATA, "pd_v3")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C27 = None


def classes27():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "model"))
    from eval_v3 import CLASSES27
    return set(CLASSES27)


def list_images(root):
    cs = classes27()
    out = []
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c)
        if not os.path.isdir(d) or c not in cs:
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append(os.path.join(d, f))
    return out


def sha(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
    except Exception:
        return None, None
    try:
        im = Image.open(path).convert("L").resize((17, 16))
        a = np.asarray(im, dtype=np.int16)
        diff = a[:, 1:] > a[:, :-1]
        bits = diff.flatten()
        as64 = np.packbits(bits).view(np.uint64)
        pad = np.zeros(4 - len(as64) % 4 if len(as64) % 4 else 0, dtype=np.uint64)
        return h.hexdigest(), np.concatenate([as64, pad])
    except Exception:
        return h.hexdigest(), None


def work(paths):
    r = []
    for p in paths:
        s, d = sha(p)
        r.append((p, s, None if d is None else d.tolist()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "extra_leakage_audit.json"))
    ap.add_argument("--thr", type=int, default=12, help="256bit dHash 的 Hamming 阈值")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()

    targets = {s: list_images(os.path.join(PD, s)) for s in ("train", "val", "test")}
    sources = {"pv_extra": list_images(os.path.join(DATA, "pv_extra"))
               if os.path.isdir(os.path.join(DATA, "pv_extra")) else [],
               "pv_cap600": []}
    pvroot = os.path.join(DATA, "pv", "Plant_leave_diseases_dataset_without_augmentation")
    for c in sorted(os.listdir(pvroot))[:999]:
        d = os.path.join(pvroot, c)
        if not os.path.isdir(d):
            continue
        files = sorted(os.listdir(d))[:600]
        sources["pv_cap600"].extend(os.path.join(d, f) for f in files)

    allp = sorted(set(sum([t for t in targets.values()] + [s for s in sources.values()], [])))
    print("待算文件 %d 个" % len(allp), flush=True)
    chunks = [allp[i::a.workers] for i in range(a.workers)]
    sig = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(work, chunks):
            for p, s, d in res:
                sig[p] = (s, None if d is None else np.array(d, dtype=np.uint64))
    print("指纹完成 %d" % len(sig), flush=True)

    rep = {"protocol": "SHA256 精确 + 16x16 灰度 dHash 感知近似(256bit)，源域 vs pd_v3 各 split",
           "hamming_threshold": a.thr, "sources": {}, "targets_n": {k: len(v) for k, v in targets.items()}}
    for sname, spaths in sources.items():
        sh = {}
        for p in spaths:
            s, _ = sig.get(p, (None, None))
            if s:
                sh.setdefault(s, []).append(p)
        entry = {"n": len(spaths), "exact_dup": {}, "near": {}}
        for tname, tpaths in targets.items():
            ex = []
            for p in tpaths:
                s, _ = sig.get(p, (None, None))
                if s and s in sh:
                    ex.append({"target": os.path.basename(p), "src": [x[len(DATA) + 1:] for x in sh[s]]})
            dmatch, dists = [], []
            tvec, tmap = [], []
            for p in tpaths:
                s2, d2 = sig.get(p, (None, None))
                if d2 is not None:
                    tvec.append(d2)
                    tmap.append(p)
            tvec = (np.stack(tvec) if tvec else np.zeros((0, 4), dtype=np.uint64)).astype(np.uint64)
            for p in spaths:
                v = sig.get(p, (None, None))[1]
                if v is None or not len(tvec):
                    continue
                x = np.ascontiguousarray(tvec ^ v.astype(np.uint64)).view(np.uint8).reshape(len(tvec), -1)
                hd = POP[x].sum(1)
                j = int(hd.argmin())
                dists.append(int(hd[j]))
                if int(hd[j]) <= a.thr:
                    dmatch.append({"src": os.path.relpath(p, DATA),
                                   "target": os.path.relpath(tmap[j], DATA),
                                   "hamming": int(hd[j])})
            entry["exact_dup"][tname] = {"n": len(ex), "examples": ex[:20]}
            entry["near"][tname] = {"n": len(dmatch), "min_dist_median": float(np.median(dists)) if dists else None,
                                    "dist_hist_16": [int(np.histogram(np.clip(dists, 0, 255), bins=np.arange(0, 257, 16))[0][k]) for k in range(16)] if dists else [],
                                    "examples": dmatch[:20]}
            print("%s vs %s: 精确%d 近似%d" % (sname, tname, len(ex), len(dmatch)), flush=True)
        rep["sources"][sname] = entry

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, (np.integer, np.floating)):
            return o.item()
        return o

    json.dump(clean(rep), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
