# -*- coding: utf-8 -*-
"""部署口径验证：完全按 app/vision.py 的配置跑 PlantDoc，得到**交付代码的真实数字**。

为什么需要这个脚本：本轮出现过"实验脚本用 3 种子均值探针（test 71.46%），
但部署的 npz 是单种子（71.24%）"以及"代码默认权重取的是 test 最优而非 val 最优"
两处不一致。任何对外数字都必须用**交付代码路径**再跑一次，不能只引用实验输出。

用法：
  HEYI_QUALITY=best python model/verify_deploy.py --data /home/ma-user/work/data --split test
  HEYI_QUALITY=balanced python model/verify_deploy.py --data /home/ma-user/work/data --split test
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402


class RawSet(Dataset):
    """返回原始字节——与线上 /diagnose 的输入形态一致（不预解码成 tensor）。"""

    def __init__(self, root):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return open(p, "rb").read(), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/ma-user/work/data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "deploy_verify.json"))
    a = ap.parse_args()

    import vision
    eng = vision.get_engine()
    cfg = {"quality": os.environ.get("HEYI_QUALITY", "balanced"),
           "dino": eng.meta.get("dino_fusion") is not None,
           "plantnet": eng.meta.get("plantnet") is not None,
           "weights": {"v7": vision.FUSE_W_V7, "dino": vision.FUSE_W_DINO,
                       "pn": vision.FUSE_W_PN}}
    print("config:", json.dumps(cfg, ensure_ascii=False), flush=True)

    ds = RawSet(os.path.join(a.data, "pd_v3", a.split))
    print("n:", len(ds), flush=True)
    ok = n = 0
    lat = []
    for batch in DataLoader(ds, batch_size=1, shuffle=False):
        b, y = batch[0][0], int(batch[1][0])
        t0 = time.time()
        r = eng.predict(b, topk=1)
        lat.append((time.time() - t0) * 1000.0)
        ok += int(r["predictions"][0]["class_id"] == CLASSES27[y])
        n += 1
        if n % 200 == 0:
            print("  %d/%d acc=%.4f" % (n, len(ds), ok / n), flush=True)

    res = {"config": cfg, "split": a.split, "n": n,
           "top1": round(ok / n, 4),
           "median_ms": round(float(np.median(lat))),
           "p95_ms": round(float(np.percentile(lat, 95)))}
    print("RESULT:", json.dumps(res, ensure_ascii=False), flush=True)

    old = {}
    if os.path.exists(a.out):
        try:
            old = json.load(open(a.out, encoding="utf-8"))
        except Exception:
            old = {}
    old[a.split + "_" + cfg["quality"]] = res
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(old, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
