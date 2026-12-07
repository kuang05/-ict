# -*- coding: utf-8 -*-
"""四路融合：用 PlantNet 微调模型（unfreeze=2）替换/补充冻结探针，并加入 DINOv2-L。

现行交付（results/deploy_verify.json）：
    v7 0.2 + DINOv2-s 0.4 + PlantNet9(冻结,3探针) 0.4 -> test 72.35%

本轮新增两个候选成员：
    · PlantNet-FT：解冻最后 2 个 block 端到端微调（pt 单模型 test 72.12%）
    · DINOv2-L   ：304M/1024-dim，取某个最优层 patch-mean

做法：分别产出各成员在 val/test 上的 27 类概率，然后用**穷举权重网格**
（步长 0.1，和=1）搜索，权重只在 val 上选，test 单次评测。
产出 results/four_way_fusion.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402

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
MDL = os.path.join(ROOT, "models", "dinov2L")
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


def nk(sd):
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


# ---------- v7 (TTA 4 view) ----------
def get_v7():
    ck = torch.load(os.path.join(CK, "best_v7_portable.pt"), map_location="cpu",
                    weights_only=False)
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(ck["classes"]))
    net.load_state_dict(nk(ck["model"]), strict=False)
    net.eval().to(DEV)
    out = {}
    for split in ("val", "test"):
        acc = None
        ys = None
        for size, flip in ((224, False), (224, True), (288, False), (288, True)):
            dl = DataLoader(CropSet(os.path.join(PD, split), make_tf(size, flip)),
                            batch_size=64, shuffle=False, num_workers=6)
            ps, yy = [], []
            with torch.no_grad():
                for x, y in dl:
                    ps.append(torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy())
                    yy.append(y.numpy())
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            ys = np.concatenate(yy)
        out[split] = (acc / 4.0, ys)
    return out


# ---------- DINOv2-small（已有 npz 探针） ----------
def get_dinos():
    from transformers import AutoModel
    d = np.load(os.path.join(CK, "dinov2_probe.npz"), allow_pickle=True)
    W = torch.as_tensor(d["weight"], dtype=torch.float32, device=DEV)
    B = torch.as_tensor(d["bias"], dtype=torch.float32, device=DEV)
    bb = AutoModel.from_pretrained(MDINOS).eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    out = {}
    for split in ("val", "test"):
        ds = Raw(os.path.join(PD, split))
        ps, ys = [], []
        with torch.no_grad():
            for imgs, y in mkdl(ds, 32):
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                z = bb(pixel_values=x).last_hidden_state[:, 0]
                ps.append(torch.softmax(z @ W.T + B, 1).cpu().numpy())
                ys.append(np.array(y))
        out[split] = (np.concatenate(ps), np.concatenate(ys))
    return out


# ---------- PlantNet 冻结探针（3 种子） ----------
def get_pn_frozen():
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(MPN, "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(MPN, "model.safetensors")), strict=False)
    bb.eval().to(DEV)
    d = np.load(os.path.join(CK, "plantnet9_probe.npz"), allow_pickle=True)
    W = torch.as_tensor(d["weight"], dtype=torch.float32, device=DEV)
    B = torch.as_tensor(d["bias"], dtype=torch.float32, device=DEV)
    L = int(d["layer"][0])
    S = int(d["size"][0])
    tf = transforms.Compose([transforms.Resize(int(S * 1.15)), transforms.CenterCrop(S),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    store = {}
    bi = min(L, len(bb.blocks) - 1)

    def hook(m, i, o):
        store["h"] = o
    hd = bb.blocks[bi].register_forward_hook(hook)
    out = {}
    try:
        for split in ("val", "test"):
            ds = Raw(os.path.join(PD, split))
            ps, ys = [], []
            with torch.no_grad():
                for imgs, y in mkdl(ds, 12):
                    x = torch.stack([tf(im) for im in imgs]).to(DEV)
                    store.clear()
                    bb(x)
                    t = store["h"][:, 1:].float().mean(1)
                    per = [torch.softmax(t @ W[i].T + B[i], 1).cpu().numpy()
                           for i in range(W.shape[0])]
                    ps.append(np.mean(per, 0))
                    ys.append(np.array(y))
            out[split] = (np.concatenate(ps), np.concatenate(ys))
    finally:
        hd.remove()
    return out


# ---------- PlantNet 微调模型（unfreeze=2） ----------
def get_pn_ft(path):
    import timm
    from safetensors.torch import load_file
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = json.load(open(os.path.join(MPN, "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(MPN, "model.safetensors")), strict=False)
    miss, unexp = bb.load_state_dict(ck["bb"], strict=False)
    assert not [k for k in miss if "head" not in k], miss[:3]
    head_w = torch.as_tensor(ck["head_w"], dtype=torch.float32, device=DEV)
    head_b = torch.as_tensor(ck["head_b"], dtype=torch.float32, device=DEV)
    bb.eval().to(DEV)
    L = ck["layer"]
    S = ck["size"]
    tf = transforms.Compose([transforms.Resize(int(S * 1.15)), transforms.CenterCrop(S),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    store = {}
    bi = min(L, len(bb.blocks) - 1)

    def hook(m, i, o):
        store["h"] = o
    hd = bb.blocks[bi].register_forward_hook(hook)
    out = {}
    try:
        for split in ("val", "test"):
            ds = Raw(os.path.join(PD, split))
            ps, ys = [], []
            with torch.no_grad():
                for imgs, y in mkdl(ds, 12):
                    x = torch.stack([tf(im) for im in imgs]).to(DEV)
                    store.clear()
                    bb(x)
                    t = store["h"][:, 1:].float().mean(1)
                    ps.append(torch.softmax(t @ head_w.T + head_b, 1).cpu().numpy())
                    ys.append(np.array(y))
            out[split] = (np.concatenate(ps), np.concatenate(ys))
    finally:
        hd.remove()
    return out


# ---------- DINOv2-L 某层 patch-mean + 线性探针 ----------
def get_d2l(layer, size, bs):
    from transformers import Dinov2Config, Dinov2Model
    from safetensors.torch import load_file
    sd = load_file(os.path.join(MDL, "model.safetensors"))
    bk = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    cfg = Dinov2Config(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                       intermediate_size=4096, patch_size=14, image_size=size,
                       num_register_tokens=0, layerscale_value=1.0,
                       use_swiglu_ffn=False, hidden_act="gelu", layer_norm_eps=1e-6)
    bb = Dinov2Model(cfg)
    bb.load_state_dict(bk, strict=False)
    bb.eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])

    def feats(root):
        ds = Raw(root)
        Z, Y = [], []
        with torch.no_grad():
            for imgs, y in mkdl(ds, bs):
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                o = bb(pixel_values=x, output_hidden_states=True)
                hs = o.hidden_states[min(layer, len(o.hidden_states) - 1)].float()
                Z.append(hs[:, 1:].mean(1).cpu().numpy())
                Y.append(np.array(y))
        return np.concatenate(Z), np.concatenate(Y)

    Ztr, Ytr = feats(os.path.join(PD, "train"))
    Zva, Yva = feats(os.path.join(PD, "val"))
    Zte, Yte = feats(os.path.join(PD, "test"))
    del bb
    torch.npu.empty_cache() if hasattr(torch, "npu") else None

    # 线性探针（3 种子平均）
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
    Xte = torch.as_tensor(Zte, dtype=torch.float32, device=DEV)
    pvs, pts = [], []
    for sd_ in (0, 1, 2):
        torch.manual_seed(sd_)
        pr = nn.Linear(Ztr.shape[1], NCLS).to(DEV)
        opt = torch.optim.AdamW(pr.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.CrossEntropyLoss()
        bv, bst = 0.0, None
        for ep in range(60):
            perm = torch.randperm(len(Ytr), device=DEV)
            for i in range(0, len(Ytr), 256):
                j = perm[i:i + 256]
                opt.zero_grad(set_to_none=True)
                lf(pr(Xtr[j]), Ytr_t[j]).backward()
                opt.step()
            with torch.no_grad():
                va = float((pr(Xva).argmax(1) == Yva_t).float().mean())
            if va > bv:
                bv, bst = va, {k: v.detach().clone() for k, v in pr.state_dict().items()}
        pr.load_state_dict(bst)
        with torch.no_grad():
            pvs.append(torch.softmax(pr(Xva), 1).cpu().numpy())
            pts.append(torch.softmax(pr(Xte), 1).cpu().numpy())
    return {"val": (np.mean(pvs, 0), Yva), "test": (np.mean(pts, 0), Yte)}


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pn-ft", default=os.path.join(CK, "pn_ft_unfreeze2.pt"))
    ap.add_argument("--d2l-layer", type=int, default=20)
    ap.add_argument("--d2l-size", type=int, default=518)
    ap.add_argument("--d2l-bs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "four_way_fusion.json"))
    a = ap.parse_args()

    members = {}
    print("v7...", flush=True)
    members["v7"] = get_v7()
    print("dinov2-s...", flush=True)
    members["dinos"] = get_dinos()
    print("plantnet-frozen...", flush=True)
    members["pn9"] = get_pn_frozen()
    if os.path.exists(a.pn_ft):
        print("plantnet-FT...", flush=True)
        try:
            members["pnft"] = get_pn_ft(a.pn_ft)
        except Exception as e:
            print("  pnft 跳过:", e, flush=True)
    print("dinov2-L (layer %d)... " % a.d2l_layer, flush=True)
    try:
        members["d2l"] = get_d2l(a.d2l_layer, a.d2l_size, a.d2l_bs)
    except Exception as e:
        print("  d2l 跳过:", e, flush=True)

    rep = {"members": {}, "fusion": {}}
    Yva = None
    Yte = None
    for k, v in members.items():
        Yva, Yte = v["val"][1], v["test"][1]
        rep["members"][k] = {"val": round(acc(v["val"][0], Yva), 4),
                             "test": round(acc(v["test"][0], Yte), 4)}
        print("  %-6s val=%.4f test=%.4f" % (k, rep["members"][k]["val"],
                                             rep["members"][k]["test"]), flush=True)

    names = list(members)
    steps = 10
    print("\n穷举融合（%d 成员，步长 0.1）..." % len(names), flush=True)
    best = None
    for combo in itertools.product(range(steps + 1), repeat=len(names)):
        if sum(combo) != steps:
            continue
        w = [c / steps for c in combo]
        fv = sum(wi * members[n]["val"][0] for wi, n in zip(w, names))
        va = acc(fv, Yva)
        key = "+".join("%.1f*%s" % (wi, n) for wi, n in zip(w, names) if wi > 0)
        if best is None or va > best[1]:
            best = (key, va, w)
    # 对最佳组合算 test
    ft = sum(wi * members[n]["test"][0] for wi, n in zip(best[2], names))
    te = acc(ft, Yte)
    rep["selected_by_val"] = {"weights": best[0], "val": round(best[1], 4),
                              "test": round(te, 4)}
    print("\nval 选定:", best[0], "val=%.4f test=%.4f" % (best[1], te), flush=True)

    # 也报「现行三路」作为对照
    if all(k in members for k in ("v7", "dinos", "pn9")):
        fv = 0.2 * members["v7"]["val"][0] + 0.4 * members["dinos"]["val"][0] + \
            0.4 * members["pn9"]["val"][0]
        ft = 0.2 * members["v7"]["test"][0] + 0.4 * members["dinos"]["test"][0] + \
            0.4 * members["pn9"]["test"][0]
        rep["baseline_three_way"] = {"val": round(acc(fv, Yva), 4),
                                     "test": round(acc(ft, Yte), 4)}
        print("对照 现行三路(0.2/0.4/0.4): val=%.4f test=%.4f" %
              (rep["baseline_three_way"]["val"], rep["baseline_three_way"]["test"]), flush=True)

    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
