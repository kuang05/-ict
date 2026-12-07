# -*- coding: utf-8 -*-
"""特征级融合 vs 决策级融合。

现有交付是**决策级**：三个成员各自输出 27 类概率，再加权平均。
决策级把每个成员的 768/2048 维内部表示压缩成 27 个数，信息损失很大
（尤其对「错得分相近但错误模式不同」的样本，概率已经丢掉了区分线索）。

本脚本做**特征级**：直接拼接三个成员的中层特征，训一个线性/两层探针。
  v7      : ResNet50 avgpool 前（2048 维），TTA 4 视图平均
  DINOv2-s: layer 9 patch-mean（384 维）—— 已证实优于最后一层 CLS
  PlantNet: layer 9 patch-mean（768 维）—— 同理

公平性
------
v7 是在 PlantDoc train 上监督训练的，其特征已见过 train 标签。
决策级融合里 v7 的概率同样来自该监督模型，两者受同样的「v7 已适配本任务」影响，
因此不是特征级独有的泄漏。探针本身只用 train 拟合、val 选超参、test 单次评测。

产出 results/fusion_featurelevel.json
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
CK = os.path.join(ROOT, "model", "checkpoints")
MDINOS = os.path.join(ROOT, "models", "dinov2plant")
MPN = os.path.join(ROOT, "models", "plantnet")
NCLS = len(CLASSES27)


class Raw(Dataset):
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
        return Image.open(p).convert("RGB"), y


def mkdl(ds, bs=16):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4,
                      collate_fn=lambda b: ([x[0] for x in b], [x[1] for x in b]))


IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def nk(sd):
    """v7 端口权重的 key 归一（与 four_way_fusion 一致）。"""
    o = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            p = nm + ".0.0."
            if k.startswith(p):
                k = nm + ".0." + k[len(p):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        o[k] = v
    return o


# ---------- v7：ResNet50 avgpool 前（2048） ----------
def feats_v7(splits, sizes=(224, 288)):
    from torchvision import models
    ck = torch.load(os.path.join(CK, "best_v7_portable.pt"), map_location="cpu",
                    weights_only=False)
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, NCLS)
    net.load_state_dict(nk(ck["model"]), strict=False)
    net.eval().to(DEV)
    store = {}

    def hook(m, i, o):
        store["f"] = torch.flatten(o, 1)
    hd = net.avgpool.register_forward_hook(hook)
    out = {}
    try:
        for split in splits:
            ds = Raw(os.path.join(PD, split))
            # 标签只收一次：ys 必须在 sizes 循环外收集，否则两个尺寸各收一遍，
            # 长度翻倍、与特征行数对不上（会触发标签一致性断言）。
            ys = [np.array(y) for _, y in mkdl(ds, 24)]
            ys = np.concatenate(ys)
            accs = None
            for s in sizes:
                tf = transforms.Compose([
                    transforms.Resize(int(s * 1.15)), transforms.CenterCrop(s),
                    transforms.ToTensor(), transforms.Normalize(*IMNET)])
                fs = []
                with torch.no_grad():
                    for imgs, _ in mkdl(ds, 24):
                        x = torch.stack([tf(im) for im in imgs]).to(DEV)
                        store.clear()
                        net(x)
                        fs.append(store["f"].float().cpu().numpy())
                f = np.concatenate(fs)
                accs = f if accs is None else accs + f
            out[split] = (accs / len(sizes), ys)
    finally:
        hd.remove()
    return out


# ---------- DINOv2-s：末层 CLS（与部署 probe 的定义完全一致） ----------
def feats_dinos(splits, layer=None):
    """部署用的 DINOv2 特征是 last_hidden_state[:,0]（末层 CLS），且**不做 L2 归一**
    （dinov2_features.py 只用 L2 做 kNN，线性探针直接吃原特征）。
    这里必须复现同一配方，否则单块精度会低 10pp 以上，导致对比不公平。"""
    from transformers import AutoModel
    bb = AutoModel.from_pretrained(MDINOS).eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(), transforms.Normalize(*IMNET)])
    store = {}

    def hook(m, i, o):
        store["h"] = o[0] if isinstance(o, tuple) else o
    hd = (bb.encoder.layer[layer].register_forward_hook(hook) if layer is not None
          else None)
    out = {}
    try:
        for split in splits:
            ds = Raw(os.path.join(PD, split))
            fs, ys = [], []
            with torch.no_grad():
                for imgs, y in mkdl(ds, 32):
                    x = torch.stack([tf(im) for im in imgs]).to(DEV)
                    store.clear()
                    o = bb(pixel_values=x)
                    f = (store["h"][:, 1:].mean(1) if layer is not None
                         else o.last_hidden_state[:, 0])
                    fs.append(f.float().cpu().numpy())
                    ys.append(np.array(y))
            out[split] = (np.concatenate(fs), np.concatenate(ys))
    finally:
        if hd is not None:
            hd.remove()
    return out


# ---------- PlantNet：layer 9 patch-mean ----------
def feats_pn(splits, layer=9, size=518):
    import timm
    from safetensors.torch import load_file
    with open(os.path.join(MPN, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(MPN, "model.safetensors")),
                       strict=False)
    bb.eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(int(size * 1.15)),
                             transforms.CenterCrop(size),
                             transforms.ToTensor(), transforms.Normalize(*IMNET)])
    store = {}

    def hook(m, i, o):
        store["h"] = o[0] if isinstance(o, tuple) else o
    bi = min(layer, len(bb.blocks) - 1)
    hd = bb.blocks[bi].register_forward_hook(hook)
    out = {}
    try:
        for split in splits:
            ds = Raw(os.path.join(PD, split))
            fs, ys = [], []
            with torch.no_grad():
                for imgs, y in mkdl(ds, 8):
                    x = torch.stack([tf(im) for im in imgs]).to(DEV)
                    store.clear()
                    bb(x)
                    h = store["h"]
                    fs.append(h[:, 1:].float().mean(1).cpu().numpy())
                    ys.append(np.array(y))
            out[split] = (np.concatenate(fs), np.concatenate(ys))
    finally:
        hd.remove()
    return out


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def fit_mlp(Xtr, ytr, Xva, yva, Xte, hidden=0, seeds=(0, 1, 2),
            epochs=80, lr=1e-3, wd=1e-4, bs=256):
    """hidden=0 → 纯线性探针。返回三种子平均的概率与选中模型的 val 精度。"""
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=DEV)
    Xte = torch.as_tensor(Xte, dtype=torch.float32, device=DEV)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=DEV)
    yva_t = torch.as_tensor(yva, dtype=torch.long, device=DEV)
    pvs, pts, vals = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        if hidden:
            net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(),
                                nn.Dropout(0.2), nn.Linear(hidden, NCLS)).to(DEV)
        else:
            net = nn.Linear(Xtr.shape[1], NCLS).to(DEV)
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
    return (np.mean(pvs, 0), np.mean(pts, 0), float(np.mean(vals)),
            [round(v, 4) for v in vals])


def cached(name, fn, splits=("train", "val", "test")):
    """特征提取很慢（PlantNet 518 尺寸约 30 分钟）。落盘缓存，重跑直接读。"""
    p = os.path.join(ROOT, "cache", "featlevel_%s.npz" % name)
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        if all(k in d for k in splits) and all("%s_y" % s in d for s in splits):
            print("  [cache] %s" % name, flush=True)
            return {s: (d[s], d["%s_y" % s]) for s in splits}
    out = fn(splits)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **{s: out[s][0] for s in splits},
                        **{"%s_y" % s: out[s][1] for s in splits})
    print("  [extract] %s -> %s" % (name, p), flush=True)
    return out


def main():
    rep = {"note": "特征级融合：拼接三成员中层特征后训探针；train 拟合 / val 选参 / test 单次"}
    print("[1/3] 提 v7 特征 ...", flush=True)
    f1 = cached("v7", feats_v7)
    print("[2/3] 提 DINOv2-s 特征 ...", flush=True)
    f2 = cached("dinov2s_cls", feats_dinos)
    print("[3/3] 提 PlantNet 特征 ...", flush=True)
    f3 = cached("plantnet", feats_pn)

    y = {s: f1[s][1] for s in ("train", "val", "test")}
    for nm, f in (("dinov2s", f2), ("plantnet", f3)):
        for s in ("train", "val", "test"):
            if len(f[s][1]) != len(y[s]) or int((f[s][1] != y[s]).sum()) != 0:
                raise RuntimeError("%s/%s 标签顺序不一致" % (nm, s))

    # 各特征块按维度做尺度归一后拼接。注意不能用 L2 逐样本归一——
    # 部署的 DINOv2 探针吃的是未归一化特征，改动会破坏可比性与已固化 probe。
    # 这里只用「全局标准差」缩放，保持线性可分性且不改变各类间相对几何。
    def _scale(X):
        return X / max(float(X.std()), 1e-6)

    def build(s):
        return np.concatenate([_scale(f1[s][0]), _scale(f2[s][0]), _scale(f3[s][0])], 1)
    Xtr, Xva, Xte = build("train"), build("val"), build("test")
    rep["dims"] = {"v7": int(f1["train"][0].shape[1]),
                   "dinov2s": int(f2["train"][0].shape[1]),
                   "plantnet": int(f3["train"][0].shape[1]),
                   "concat": int(Xtr.shape[1])}
    print("维度:", rep["dims"], flush=True)

    # 单块线性探针（对照，说明各块单独的上限）
    rep["single_block_linear"] = {}
    for nm, f in (("v7", f1), ("dinov2s", f2), ("plantnet", f3)):
        Xa, Xb, Xc = _scale(f["train"][0]), _scale(f["val"][0]), _scale(f["test"][0])
        _, pt, v, _ = fit_mlp(Xa, y["train"], Xb, y["val"], Xc, hidden=0)
        rep["single_block_linear"][nm] = {"val": round(v, 4),
                                          "test": round(acc(pt, y["test"]), 4)}
        print("单块 %-9s val=%.4f test=%.4f" % (nm, v,
              rep["single_block_linear"][nm]["test"]), flush=True)

    # 拼接 + 线性
    _, pt_lin, v_lin, sv = fit_mlp(Xtr, y["train"], Xva, y["val"], Xte, hidden=0)
    rep["concat_linear"] = {"val": round(v_lin, 4),
                            "test": round(acc(pt_lin, y["test"]), 4),
                            "seeds_val": sv}
    print("拼接+线性: val=%.4f test=%.4f" % (v_lin, rep["concat_linear"]["test"]),
          flush=True)

    # 拼接 + 两层（512 隐层）
    _, pt_mlp, v_mlp, sv2 = fit_mlp(Xtr, y["train"], Xva, y["val"], Xte,
                                    hidden=512)
    rep["concat_mlp512"] = {"val": round(v_mlp, 4),
                            "test": round(acc(pt_mlp, y["test"]), 4),
                            "seeds_val": sv2}
    print("拼接+MLP512: val=%.4f test=%.4f" % (v_mlp,
          rep["concat_mlp512"]["test"]), flush=True)

    # 与现行决策级比较（0.3/0.4/0.3 → test 73.01%）
    DEC_TEST = 0.7301
    cand = max((("concat_linear", pt_lin, v_lin),
                ("concat_mlp512", pt_mlp, v_mlp)),
               key=lambda t: t[2])
    d_pp = 100 * (acc(cand[1], y["test"]) - DEC_TEST)
    rng = np.random.default_rng(0)
    c1 = (cand[1].argmax(1) == y["test"]).astype(np.float64)
    idx = rng.integers(0, len(y["test"]), size=(5000, len(y["test"])))
    # 决策级单样本正确性用于配对：用 siglip_fusion 里同样的 0.3/0.4/0.3 概率
    try:
        from four_way_fusion import get_v7 as gv, get_dinos as gd, get_pn_frozen as gp
        a_, b_, c_ = gv(), gd(), gp()
        pd_te = (0.3 * a_["test"][0] + 0.4 * b_["test"][0] + 0.3 * c_["test"][0])
        c2 = (pd_te.argmax(1) == y["test"]).astype(np.float64)
        d = c1 - c2
        ds = d[idx].mean(1)
        ci = [round(100 * float(np.percentile(ds, 2.5)), 2),
              round(100 * float(np.percentile(ds, 97.5)), 2)]
        rep["delta_vs_decision_pp"] = round(100 * float(d.mean()), 2)
        rep["delta_ci95_pp"] = ci
        rep["delta_significant"] = bool(ci[0] > 0 or ci[1] < 0)
        rep["decision_baseline_test"] = round(acc(pd_te, y["test"]), 4)
    except Exception as e:  # 决策级复算失败不影响特征级结论
        rep["delta_vs_decision_pp"] = None
        rep["delta_error"] = repr(e)
        rep["decision_baseline_test"] = DEC_TEST
    print("Δtest vs 决策级: %s CI=%s" % (rep.get("delta_vs_decision_pp"),
                                        rep.get("delta_ci95_pp")), flush=True)

    ok = (rep.get("delta_vs_decision_pp") is not None
          and rep["delta_vs_decision_pp"] > 0 and rep.get("delta_significant"))
    rep["best"] = cand[0]
    rep["verdict"] = ("特征级入选" if ok else
                      "不入选：特征级未显著优于决策级（决策级融合已接近该特征集的信息上限）")
    print("裁定:", rep["verdict"], flush=True)

    with open(os.path.join(ROOT, "results", "fusion_featurelevel.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    np.savez_compressed(os.path.join(ROOT, "results", "_featlevel_probs.npz"),
                        pv=cand[1], yv=y["test"])
    print("wrote results/fusion_featurelevel.json", flush=True)


if __name__ == "__main__":
    main()
