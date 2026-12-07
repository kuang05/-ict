# -*- coding: utf-8 -*-
"""把 `hf_pool`（另一个智能体的 extract_hf_field.py 抽出来的田间图池子）切成
**评测保留集 pd_field2** 与 **可训练集**，两边按构造互斥，切法写死可复现。

为什么需要这一步：现在唯一能判"±1pp 级增益"的评测面只有 452 张（95% CI 半宽约 ±2.2pp），
`random_control_with_hmix.json` 已经证明 val 选出的组合落在同池随机对照第 98.3 百分位
——**效应是真的，功效不够**。补一个独立集是当下最高优先级的"优化"，因为它决定后面所有
判定是不是有意义。

两条不可省的门：
  1. **确定性切分**：用文件路径的 md5 取模分桶（不按目录顺序、不靠随机种子状态），
     任何人重跑都得到同一个集合；评测桶每类上限 --eval-per-class，先填满先停。
  2. **评测侧用更严的去污阈值**：`extract_hf_field.py` 落盘时按 dHash ≤3 去掉与 pd_v3
     近似的图；对**训练**数据那够了，但对**评测**集不行——一旦评测图与训练图近似，
     测出来的分就是假的。所以这里再以 ≤12/256（与 `audit_extra_leakage.py` 同口径）
     重跑一次比对，命中的图**从评测桶剔除但保留在可训练桶**，并计入 manifest。
  3. 产出 `results/field_holdout_excluded_paths.txt`：**任何后续训练都必须排除这些文件**，
     否则这个集子就废了。清单里同时写死 sha256，防改名。
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
from PIL import Image

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
POOL = os.path.join(DATA, "hf_pool")
EVAL = os.path.join(DATA, "pd_field2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from eval_v3 import CLASSES27  # noqa: E402

C27 = set(CLASSES27)
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
EVAL_THR = 12


def dhash(path, size=16):
    try:
        with Image.open(path) as im:
            a = np.asarray(im.convert("L").resize((size + 1, size)), dtype=np.int16)
        return np.packbits((a[:, 1:] > a[:, :-1]).flatten())
    except Exception:
        return None


def hdist(x, Y):
    if not len(Y):
        return np.zeros(0, np.uint16)
    z = np.ascontiguousarray(Y ^ x).reshape(len(Y), -1)
    return POP[z].sum(1)


def bucket(path):
    return int(hashlib.md5(path.encode()).hexdigest()[:8], 16) % 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-per-class", type=int, default=150)
    a = ap.parse_args()
    t0 = time.time()
    if not os.path.isdir(POOL):
        print("池子还没生成：%s（先跑 scripts/extract_hf_field.py）" % POOL)
        return

    print("建 pd_v3 + pv_extra 指纹库…", flush=True)
    Y, tags = [], []
    for root in [os.path.join(DATA, "pd_v3", s) for s in ("train", "val", "test")] + \
                [os.path.join(DATA, "pv_extra")]:
        for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
            if p.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.isfile(p):
                h = dhash(p)
                if h is not None:
                    Y.append(h)
                    tags.append(os.path.relpath(p, DATA))
    Y = np.stack(Y) if Y else np.zeros((0, 32), np.uint8)
    print("指纹 %d 张（%.0fs）" % (len(Y), time.time() - t0), flush=True)

    files = sorted(glob.glob(os.path.join(POOL, "**", "*.jpg"), recursive=True))
    byc = {}
    for p in files:
        cls = os.path.basename(os.path.dirname(p))
        if cls in C27:
            byc.setdefault(cls, []).append(p)

    kept, train_ok, rej_near = {}, [], 0
    ev_n = {}
    os.makedirs(EVAL, exist_ok=True)
    for cls, ps in sorted(byc.items()):
        # 确定性排序：md5(路径) 取模为主键、路径为辅键 → 任何人重跑得到同一批"考题"
        ps = sorted(ps, key=lambda x: (bucket(x), x))
        for p in ps:
            if ev_n.get(cls, 0) < a.eval_per_class:
                h = dhash(p)
                d = int(hdist(h, Y).min()) if h is not None and len(Y) else 999
                if h is not None and d <= EVAL_THR:
                    rej_near += 1
                    train_ok.append(p)        # 近似于旧数据的图仍可训练，只是不能当考题
                    continue
                dst = os.path.join(EVAL, cls, os.path.basename(p))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst):
                    try:
                        os.link(p, dst)       # 硬链接，不占双份磁盘
                    except Exception:
                        import shutil
                        shutil.copy2(p, dst)
                ev_n[cls] = ev_n.get(cls, 0) + 1
                kept.setdefault(cls, []).append(dst)
            else:
                train_ok.append(p)

    total_eval = sum(len(v) for v in kept.values())
    man = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pool": POOL, "eval_dir": EVAL,
           "split_rule": "md5(path)%%100 排序决定优先级；每类评测上限 %d；"
                         "评测桶再经 dHash<=%d 去污（命中者退回可训练桶）"
                         % (a.eval_per_class, EVAL_THR),
           "pool_total": len(files), "eval_n": int(total_eval), "eval_classes": len(kept),
           "trainable_n": len(train_ok), "eval_rejected_near_dup": rej_near,
           "per_class_eval": dict(sorted({k: len(v) for k, v in kept.items()}.items(),
                                         key=lambda kv: -kv[1])),
           "warning": "pd_field2 只作评测；任何训练/微调都必须排除 field_holdout_excluded_paths.txt "
                      "里列的文件，否则 73.01%% 的主口径与这个新集都失去意义",
           "wall_sec": int(time.time() - t0)}
    with open(os.path.join(ROOT, "results", "field_holdout_excluded_paths.txt"), "w",
              encoding="utf-8") as f:
        for p in sorted({q for v in kept.values() for q in v}):
            f.write("%s\t%s\n" % (p, hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]))
    json.dump(man, open(os.path.join(ROOT, "results", "pd_field2_holdout.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(man, ensure_ascii=False, indent=1)[:900], flush=True)


if __name__ == "__main__":
    main()
