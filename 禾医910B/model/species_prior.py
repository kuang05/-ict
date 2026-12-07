# -*- coding: utf-8 -*-
"""把 PlantNet 的 7806 类物种分类头当语义先验（真·迁移学习）。

现状
----
交付里 PlantNet 只被当作**特征提取器**：取 layer 9 patch-mean，接一个从零训的
27 类线性探针。这丢掉了 PlantCLEF 预训练最有价值的东西——**它已经会分 7806 个物种**。

迁移思路
--------
物种 → 作物 是**确定性映射**（番茄的某个物种只可能是番茄）。
因此 PlantNet 的物种后验 p_species(7806) 在「这是哪种作物」上信息量远高于
任一 768 维特征向量。做法：

  1. 取 PlantNet 的 head 输出（7806 维 logits），softmax 得物种后验 q
  2. 用 **PlantDoc train 标签**学「物种 → 27 类」映射矩阵 M（7806×27）：
        M[s, c] = P(class c | species s)，按 train 中实际出现的样本统计 + 平滑
     这一步是监督的，但只用 train，不碰 val/test。
  3. 融合概率：p_final ∝ p_probe · (q·M)^β
     β 在 val 上选（β=0 即退回纯探针，保证不劣于基线）

为什么可能有效
--------------
· 物种头的 7806 维输出比 768 维特征**更贴近判别任务**（它就是分类器输出）；
· 「物种→作物」映射是**极低熵**的（7806→27，且大量物种在 train 中从未出现，
  这些物种的概率质量会被平滑统一处理）；
· 与探针互补：探针学的是"病斑长什么样"，物种头学的是"这是什么植物"，
  两者错误模式独立。

风险与对策
----------
· 7806×27 的 M 有 21 万参数，但**由 train 样本统计得出，不是梯度优化**，
  自由度实际由 6720 个 train 样本决定；对未见物种统一回退到先验分布。
· 若 β 在 val 上选到 0，说明无效，如实记录。

产出 results/species_prior.json
"""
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

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
MPN = os.path.join(ROOT, "models", "plantnet")
NCLS = len(CLASSES27)
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EPS = 1e-9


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


def build_pn(size=518):
    import timm
    from safetensors.torch import load_file
    with open(os.path.join(MPN, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(MPN, "model.safetensors")),
                       strict=False)
    return bb.eval().to(DEV), int(cfg.get("num_classes") or 0)


@torch.no_grad()
def species_logits(bb, split, size=518, bs=8):
    """返回 (n, 7806) 的物种 logits 与 (n,) 的 27 类标签。"""
    ds = Raw(os.path.join(PD, split), size)
    L, Y = [], []
    for x, y in mkdl(ds, bs):
        out = bb(x.to(DEV))
        L.append(out.float().cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(L), np.concatenate(Y)


def build_map(Ltr, ytr, n_sp, smooth=1.0):
    """M[s,c] = P(c | species=s)，用 train 统计 + 拉普拉斯平滑。
    未见物种的整行回退到 27 类先验（平滑后的类边缘分布）。"""
    prior = np.bincount(ytr, minlength=NCLS).astype(np.float64)
    prior = (prior + smooth) / (prior.sum() + smooth * NCLS)
    M = np.tile(prior, (n_sp, 1))
    sp = Ltr.argmax(1)                       # train 中每个样本的预测物种
    cnt = np.zeros((n_sp, NCLS), dtype=np.float64)
    np.add.at(cnt, (sp, ytr), 1.0)
    seen = cnt.sum(1) > 0
    M[seen] = (cnt[seen] + smooth * prior[None, :]) / \
              (cnt[seen].sum(1, keepdims=True) + smooth)
    return M, int(seen.sum()), prior


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    rep = {"note": "物种头语义先验：M 由 train 统计；β 在 val 选；test 单次"}
    print("[1/3] 加载 PlantNet ...", flush=True)
    bb, n_sp = build_pn()
    rep["n_species"] = n_sp

    cp = os.path.join(ROOT, "cache", "species_logits.npz")
    if os.path.exists(cp):
        d = np.load(cp, allow_pickle=True)
        Ltr, ytr = d["Ltr"], d["ytr"]
        Lva, yva = d["Lva"], d["yva"]
        Lte, yte = d["Lte"], d["yte"]
        print("  [cache] species_logits", flush=True)
    else:
        print("[2/3] 提物种 logits（518 尺寸，较慢）...", flush=True)
        Ltr, ytr = species_logits(bb, "train")
        Lva, yva = species_logits(bb, "val")
        Lte, yte = species_logits(bb, "test")
        os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
        np.savez_compressed(cp, Ltr=Ltr, ytr=ytr, Lva=Lva, yva=yva, Lte=Lte, yte=yte)
        print("  cached ->", cp, flush=True)

    # 物种后验（温度 1 的 softmax；PlantNet 的 head 已含 temperature，直接 softmax）
    def post(L):
        z = L - L.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    Qtr, Qva, Qte = post(Ltr), post(Lva), post(Lte)

    print("[3/3] 建 物种→27类 映射 ...", flush=True)
    M, n_seen, prior = build_map(Ltr, ytr, n_sp)
    rep["species_seen_in_train"] = n_seen
    rep["species_seen_ratio"] = round(n_seen / n_sp, 4)

    # 物种头的直接迁移精度（q·M）
    Ptr, Pva, Pte = Qtr @ M, Qva @ M, Qte @ M
    rep["species_map_only"] = {"val": round(acc(Pva, yva), 4),
                              "test": round(acc(Pte, yte), 4)}
    print("纯物种映射: val=%.4f test=%.4f" % (
        rep["species_map_only"]["val"], rep["species_map_only"]["test"]), flush=True)

    # 现有 27 类探针概率（复用 four_way_fusion 的 PlantNet9 冻结探针）
    from four_way_fusion import get_pn_frozen
    print("取 PlantNet9 冻结探针概率 ...", flush=True)
    pf = get_pn_frozen()
    p_va, p_te = pf["val"][0], pf["test"][0]
    v_probe = acc(p_va, yva)
    t_probe = acc(p_te, yte)
    rep["probe_only"] = {"val": round(v_probe, 4), "test": round(t_probe, 4)}
    print("纯探针: val=%.4f test=%.4f" % (v_probe, t_probe), flush=True)

    # 融合：p ∝ p_probe^(1-β) · (q·M)^β，β 在 val 上选
    def blend(pp, ps, b):
        z = (1 - b) * np.log(np.clip(pp, 1e-12, None)) + b * np.log(np.clip(ps, 1e-12, None))
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    sweep = []
    for b in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        sweep.append({"beta": b, "val": round(acc(blend(p_va, Pva, b), yva), 4)})
    rep["beta_sweep_val"] = sweep
    print("β 扫描:", sweep, flush=True)

    # 并列时取较小 β（更保守，更接近已固化的基线）
    b_best = max(sweep, key=lambda t: (t["val"], -t["beta"]))["beta"]
    pv = blend(p_va, Pva, b_best)
    pt = blend(p_te, Pte, b_best)
    rep["blend"] = {"beta": b_best, "val": round(acc(pv, yva), 4),
                    "test": round(acc(pt, yte), 4)}
    print("融合 β=%.1f: val=%.4f test=%.4f" % (b_best, rep["blend"]["val"],
                                              rep["blend"]["test"]), flush=True)

    d = (pt.argmax(1) == yte).astype(np.float64) - \
        (p_te.argmax(1) == yte).astype(np.float64)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(yte), size=(5000, len(yte)))
    ds_ = d[idx].mean(1)
    rep["delta_test_pp"] = round(100 * float(d.mean()), 2)
    rep["delta_ci95_pp"] = [round(100 * float(np.percentile(ds_, 2.5)), 2),
                            round(100 * float(np.percentile(ds_, 97.5)), 2)]
    rep["delta_significant"] = bool(rep["delta_ci95_pp"][0] > 0
                                    or rep["delta_ci95_pp"][1] < 0)
    print("Δtest vs 纯探针: %+.2fpp CI=%s" % (rep["delta_test_pp"],
                                             rep["delta_ci95_pp"]), flush=True)

    ok = rep["delta_test_pp"] > 0 and rep["delta_significant"] and b_best > 0
    rep["verdict"] = ("入选" if ok else
                      "不入选：物种先验未显著优于纯探针（β 选到 0 或增益不显著）")
    print("裁定:", rep["verdict"], flush=True)

    # 保存融合后概率，供后续替换 PlantNet 成员做三路复核
    np.savez_compressed(os.path.join(ROOT, "results", "_plantnet_species.npz"),
                        pv=pv, pt=pt, yv=yva, yt=yte)
    with open(os.path.join(ROOT, "results", "species_prior.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/species_prior.json", flush=True)


if __name__ == "__main__":
    main()
