# -*- coding: utf-8 -*-
"""把 PlantNet 探针从线性换成 MLP128，在**完整交付口径**下验证。

为什么这一步值得做（本轮唯一 val/test 同向的候选）
------------------------------------------------
probe_capacity 实测：
    plantnet linear  val 75.77% / test 71.02%
    plantnet mlp128  val 74.00% / test **74.12%**   ← test +3.1pp
    plantnet mlp256  val 74.47% / test 72.57%
融合级（v7 线性头 + dino linear + plantnet mlp128）test 73.89%，基线 71.46%。

但 probe_capacity 里的 v7 是**线性头近似**（test 67.04%，真实是 69.03%），
所以那个融合绝对值不能对外。必须在真实成员概率上重算。

本脚本：
  1. 用 get_v7 / get_dinos / get_pn_frozen 拿真实成员概率（与交付一致，v7 含 TTA4）
  2. 单独重训 PlantNet MLP128 探针，产出 val/test 概率
  3. 在真实三成员上重搜权重（只在 val），test 单评
  4. 配对 bootstrap CI 判定

判据：test CI 下界 > 0 且 val 也有增益，才进交付。

产出 results/plantnet_mlp_delivery.json
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

DEV = "cpu"          # 探针很小，CPU 即可，避免与其它任务抢 NPU 上下文
PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
MPN = os.path.join(ROOT, "models", "plantnet")
NCLS = len(CLASSES27)
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Raw(Dataset):
    def __init__(self, root, size):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))
        self.tf = transforms.Compose([
            transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
            transforms.ToTensor(), transforms.Normalize(*IMNET)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def mkdl(ds, bs=8):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)


def pn_feats(layer=9, size=518):
    """layer 9 patch-mean 特征（与部署探针同定义）。带缓存。"""
    cp = os.path.join(ROOT, "cache", "pn_layer9_feats.npz")
    if os.path.exists(cp):
        d = np.load(cp, allow_pickle=True)
        return {s: (d[s], d[s + "_y"]) for s in ("train", "val", "test")}
    import timm
    from safetensors.torch import load_file
    with open(os.path.join(MPN, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(MPN, "model.safetensors")),
                       strict=False)
    bb.eval().to("cpu")
    store = {}

    def hook(m, i, o):
        store["h"] = o[0] if isinstance(o, tuple) else o
    bi = min(layer, len(bb.blocks) - 1)
    hd = bb.blocks[bi].register_forward_hook(hook)
    out = {}
    try:
        for split in ("train", "val", "test"):
            ds = Raw(os.path.join(PD, split), size)
            fs, ys = [], []
            with torch.no_grad():
                for x, y in mkdl(ds):
                    store.clear()
                    bb(x)
                    fs.append(store["h"][:, 1:].mean(1).numpy())
                    ys.append(y.numpy())
            out[split] = (np.concatenate(fs).astype(np.float32),
                          np.concatenate(ys))
    finally:
        hd.remove()
    np.savez_compressed(cp, **{s: out[s][0] for s in out},
                        **{s + "_y": out[s][1] for s in out})
    return out


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def grid(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step])


def search(P, y, step=10):
    best = (-1, None)
    for w in grid(len(P), step):
        v = acc(norm(sum(wi * p for wi, p in zip(w, P))), y)
        if v > best[0]:
            best = (v, w)
    return best


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def train_mlp(Xtr, ytr, Xva, yva, Xte, hidden=128, drop=0.3, seeds=(0, 1, 2),
              epochs=100, lr=1e-3, wd=1e-3, bs=256):
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=DEV)
    Xte = torch.as_tensor(Xte, dtype=torch.float32, device=DEV)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=DEV)
    yva_t = torch.as_tensor(yva, dtype=torch.long, device=DEV)
    pvs, pts, vals = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(),
                            nn.Dropout(drop), nn.Linear(hidden, NCLS)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lf = nn.CrossEntropyLoss()
        bv, bst = -1.0, None
        for _ in range(epochs):
            perm = torch.randperm(len(ytr), device=DEV)
            for i in range(0, len(ytr), bs):
                j = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lf(net(Xtr[j]), ytr_t[j]).backward()
                opt.step()
            with torch.no_grad():
                v = float((net(Xva).argmax(1) == yva_t).float().mean())
            if v > bv:
                bv = v
                bst = {k: t.detach().clone() for k, t in net.state_dict().items()}
        net.load_state_dict(bst)
        net.eval()
        with torch.no_grad():
            pvs.append(torch.softmax(net(Xva), 1).cpu().numpy())
            pts.append(torch.softmax(net(Xte), 1).cpu().numpy())
        vals.append(bv)
    return np.mean(pvs, 0), np.mean(pts, 0), float(np.mean(vals)), vals


def main():
    rep = {"note": "真实成员概率 + MLP128 探针；权重只在 val 搜；test 单次"}
    from four_way_fusion import get_v7, get_dinos, get_pn_frozen

    print("[1/3] 真实成员概率（v7 TTA4 / dino / plantnet 线性）...", flush=True)
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    yv, yt = a["val"][1], a["test"][1]
    for nm, (p, y) in zip(("dino", "pn"), [(b["val"][0], b["val"][1]),
                                           (c["val"][0], c["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致: %s" % nm)

    print("[2/3] 提 PlantNet layer9 特征...", flush=True)
    F = pn_feats()
    if not (int((F["val"][1] != yv).sum()) == 0 and int((F["test"][1] != yt).sum()) == 0):
        raise RuntimeError("PlantNet 特征标签顺序与成员概率不一致")

    def sc(X):
        return X / max(float(X.std()), 1e-6)

    pv_mlp, pt_mlp, v_mlp, seeds = train_mlp(sc(F["train"][0]), F["train"][1],
                                             sc(F["val"][0]), F["val"][1],
                                             sc(F["test"][0]), F["test"][1])
    rep["plantnet_probe"] = {
        "linear": {"val": round(acc(c["val"][0], yv), 4),
                   "test": round(acc(c["test"][0], yt), 4)},
        "mlp128": {"val": round(acc(pv_mlp, yv), 4),
                   "test": round(acc(pt_mlp, yt), 4),
                   "seeds_val": [round(v, 4) for v in seeds]}}
    print("  plantnet linear val=%.4f test=%.4f | mlp128 val=%.4f test=%.4f"
          % (rep["plantnet_probe"]["linear"]["val"],
             rep["plantnet_probe"]["linear"]["test"],
             rep["plantnet_probe"]["mlp128"]["val"],
             rep["plantnet_probe"]["mlp128"]["test"]), flush=True)

    print("[3/3] 真实三成员融合重搜权重...", flush=True)
    Vb = [a["val"][0], b["val"][0], c["val"][0]]
    Tb = [a["test"][0], b["test"][0], c["test"][0]]
    vb, wb = search(Vb, yv)
    pb = norm(sum(w * p for w, p in zip(wb, Tb)))

    Vc = [a["val"][0], b["val"][0], pv_mlp]
    Tc = [a["test"][0], b["test"][0], pt_mlp]
    vc, wc = search(Vc, yv)
    pc = norm(sum(w * p for w, p in zip(wc, Tc)))

    rep["baseline"] = {"weights": wb.tolist(), "val": round(vb, 4),
                       "test": round(acc(pb, yt), 4)}
    rep["candidate_mlp"] = {"weights": wc.tolist(), "val": round(vc, 4),
                            "test": round(acc(pc, yt), 4)}
    d = (pc.argmax(1) == yt).astype(np.float64) - (pb.argmax(1) == yt).astype(np.float64)
    rep["delta_pp"] = round(100 * float(d.mean()), 2)
    rep["delta_ci95_pp"] = boot(d)
    rep["delta_significant"] = bool(rep["delta_ci95_pp"][0] > 0
                                    or rep["delta_ci95_pp"][1] < 0)
    print("  基线 val=%.4f test=%.4f | 候选 val=%.4f test=%.4f"
          % (vb, rep["baseline"]["test"], vc, rep["candidate_mlp"]["test"]), flush=True)
    print("  Δtest=%+.2fpp CI=%s" % (rep["delta_pp"], rep["delta_ci95_pp"]), flush=True)

    ok = (rep["delta_pp"] > 0 and rep["delta_ci95_pp"][0] > 0
          and vc > vb)
    rep["verdict"] = ("MLP128 探针入选，可进交付" if ok else
                      "不入选：融合级增益不显著（CI 跨 0），保留线性探针")
    print("裁定:", rep["verdict"], flush=True)

    if ok:
        np.savez_compressed(os.path.join(ROOT, "results", "_plantnet_mlp128.npz"),
                            pv=pv_mlp, pt=pt_mlp, yv=yv, yt=yt)
        print("  概率已存 results/_plantnet_mlp128.npz", flush=True)

    with open(os.path.join(ROOT, "results", "plantnet_mlp_delivery.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/plantnet_mlp_delivery.json", flush=True)


if __name__ == "__main__":
    main()
