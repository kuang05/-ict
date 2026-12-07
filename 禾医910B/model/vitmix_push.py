# -*- coding: utf-8 -*-
"""把最强融合成员（PlantNet ViT-B/14 第9层 patch-mean，冻结探针 test 71.46%）升级为**混合域端到端微调**。

为什么这条没试过、且是剩下最大的杠杆：
  · `plantnet_finetune.py` 之前只解冻 2/4 block，但**训练集只有 pd_v3/train 6,720 张（纯目标域）**；
    v7 之所以高出同协议纯 PlantDoc 基线，靠的正是 "PV27 + pv_extra + PD-train×3" 混合**源域**配方。
    两者的组合（强主干 × 混合域）从来没跑过。
  · 之前的微调**没保存 best-val checkpoint**（脚本自己承认只报最后一轮 test）。本脚本每轮 val
    提升即全量存盘，最终用 best-val 权重评 test。
  · 三路融合 oracle 83.41%（至少一路对），当前只捕获 73.01%；提升单成员质量是唯一不依赖
    "找到新信号" 的涨分路径（见 results/error_anatomy.json）。

协议（全仓一致，违反即作废）：
  1. 选点只用 val(1714)；test(452) 只在最后评一次；
  2. 训练前先复现已有成员：本脚本的截断式主干必须与 `fusion_rules.get_pn()` 逐样本概率对齐
     （max|Δp| < 0.02），否则中止——这是防"R50 网络装 R101 权重"那类静默错误的闸门；
  3. 融合权重同样只在 val 上格点搜；3 成员组与 4 成员组各自 val 选点后再比 test，
     Δtest 做配对 bootstrap 95% CI（<1.5pp 不算有效）。
"""
import argparse
import json
import os
import random
import sys
import time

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
from fusion_rules import DEV, PD, get_dinos, get_pn, get_v7  # noqa: E402

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
PV = os.path.join(DATA, "pv", "Plant_leave_diseases_dataset_without_augmentation")
EXTRA = os.path.join(DATA, "pv_extra")
CK = os.path.join(ROOT, "model", "checkpoints")
SIZE, LAYER, NCLS = 518, 9, len(CLASSES27)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
C2I = {c: i for i, c in enumerate(CLASSES27)}
MIX_P = 0.0      # 由 --mix-p 覆盖；0 = 关闭（默认，保持既有实验可复现）
MIX_ALPHA = 0.1
REP = {}
PROG = ""


def log(msg):
    line = "%s | %s" % (time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    REP.setdefault("log", []).append(line)
    if PROG:
        with open(PROG, "w", encoding="utf-8") as f:
            json.dump(REP, f, ensure_ascii=False, indent=1)


def tf_train():
    return transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.08),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def tf_eval():
    return transforms.Compose([
        transforms.Resize(int(SIZE * 1.15)), transforms.CenterCrop(SIZE),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ListDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            return self.tf(Image.open(p).convert("RGB")), y
        except Exception:
            return self.tf(Image.new("RGB", (SIZE, SIZE))), y


def scan_split(root):
    """枚举顺序与 fusion_rules.Raw / export_dinov2_probe 完全一致（保证概率行对齐）。"""
    items = []
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c)
        if not os.path.isdir(d) or c not in C2I:
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((os.path.join(d, f), C2I[c]))
    return items


def scan_src(root, cap=0):
    items = []
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c)
        if not os.path.isdir(d) or c not in C2I:
            continue
        fs = [f for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if cap:
            fs = fs[:cap]
        items.extend((os.path.join(d, f), C2I[c]) for f in fs)
    return items


def load_pn(truncate=True):
    """PlantNet ViT-B/14 主干；truncate=True 时丢弃第 LAYER 层之后的 block（特征完全等价，省 25% 算力）。"""
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    sd = load_file(os.path.join(ROOT, "models", "plantnet", "model.safetensors"))
    if truncate:
        keep = [k for k in sd if not k.startswith("blocks.") or
                int(k.split(".")[1]) <= LAYER]
        sd = {k: v for k, v in sd.items() if k in keep}
        bb.blocks = nn.Sequential(*list(bb.blocks)[:LAYER + 1])
    missing = bb.load_state_dict(sd, strict=False)
    if getattr(missing, "missing_keys", None):
        mk = [m for m in missing.missing_keys if not m.startswith(("head", "fc", "norm"))]
        if mk:
            log("WARN 主干缺键 %d 个（示例 %s）" % (len(mk), mk[:3]))
    return bb, LAYER


def mixstyle_tokens(z, p=0.5, alpha=0.1):
    """MixStyle 作用于 ViT 的 token 序列：把每个样本的**通道级一/二阶统计量**与同 batch
    另一个样本做凸组合（Kazumori & Yamaida, CVPR 2021 的思路；本仓 v7 用它做域泛化）。

    z: (B, N, C) 第 LAYER 层的 token（含前缀，统计只在 patch 部分算，避免 cls/reg 干扰）。
    训练期且 p>0 才生效；**p=0 时原样返回**（默认关闭 → 不改变现有实验行为）。
    """
    if p <= 0.0 or z.shape[0] < 2 or not torch.is_grad_enabled():
        return z
    if float(torch.rand(1)) > p:
        return z
    mu = z.mean(dim=1, keepdim=True)                      # (B,1,C)
    sd = z.std(dim=1, keepdim=True).clamp_min(1e-6)
    perm = torch.randperm(z.shape[0], device=z.device)
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    mu_m = lam * mu + (1 - lam) * mu[perm]
    sd_m = lam * sd + (1 - lam) * sd[perm]
    return (z - mu) / sd * sd_m + mu_m


class PatchMeanNet(nn.Module):
    """主干 + 第 LAYER 层 patch-mean + 线性头（与部署口径一致）。"""

    def __init__(self, bb, ncls=NCLS, mix_p=0.0, mix_alpha=0.1):
        super().__init__()
        self.bb = bb
        self.head = nn.Linear(bb.embed_dim, ncls)
        self.mix_p, self.mix_alpha = mix_p, mix_alpha
        self._h = None
        bb.blocks[LAYER].register_forward_hook(self._save)

    def _save(self, mod, inp, out):
        self._h = out

    def forward(self, x):
        self._h = None
        self.bb(x)
        if self._h is None:
            raise RuntimeError("hook 未触发")
        z = self._h[:, 1:].float()                       # patch tokens（前缀不参与统计混合）
        z = mixstyle_tokens(z, getattr(self, "mix_p", 0.0), getattr(self, "mix_alpha", 0.1))
        return self.head(z.mean(1))


@torch.no_grad()
def probs(net, items, bs=32, flip=False, amp=False):
    net.eval()
    dl = DataLoader(ListDS(items, tf_eval()), batch_size=bs, shuffle=False, num_workers=8)
    out = []
    for x, _ in dl:
        x = x.to(DEV)
        if amp and DEV == "npu":
            with torch.autocast("npu", dtype=torch.bfloat16):
                l1 = net(x).float()
            p = torch.softmax(l1, 1)
            if flip:
                l2 = net(x.flip(3)).float()
                p = (p + torch.softmax(l2, 1)) / 2.0
        else:
            p = torch.softmax(net(x), 1)
            if flip:
                p = (p + torch.softmax(net(x.flip(3)), 1)) / 2.0
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def boot_ci(pa, pb, y, n=2000, seed=7):
    ca = (np.asarray(pa).argmax(1) == np.asarray(y)).astype(int)
    cb = (np.asarray(pb).argmax(1) == np.asarray(y)).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def grid_fuse(mem, keys, yv, yt, step=0.1):
    """权重只在 val 上格点搜（并列取最接近均匀），test 单次。"""
    def combos(k, rem):
        if k == 1:
            return [[round(rem, 4)]]
        o, x = [], 0.0
        while x <= rem + 1e-9:
            for tail in combos(k - 1, rem - x):
                o.append([round(x, 4)] + tail)
            x += step
        return o

    best = None
    allw = combos(len(keys), 1.0)
    Pv = np.stack([mem[k]["val"] for k in keys])
    Pt = np.stack([mem[k]["test"] for k in keys])
    ties = []
    for w in allw:
        a = acc((np.asarray(w)[:, None, None] * Pv).sum(0), yv)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    w = min(ties, key=lambda t: sum(abs(x - 1.0 / len(keys)) for x in t))
    ft = (np.asarray(w)[:, None, None] * Pt).sum(0)
    fv = (np.asarray(w)[:, None, None] * Pv).sum(0)
    return {"members": keys, "weights": dict(zip(keys, w)), "n_ties": len(ties),
            "val": round(acc(fv, yv), 4), "test": round(acc(ft, yt), 4),
            "_ft": ft, "_fv": fv}


def base_members():
    """三个既有成员的概率。首次算完缓存到 results/_base_members.npz，
    崩溃/重跑不必再花 6 分钟重推 2,166 张（成员本身已被 deploy_verify 复核过）。"""
    cache = os.path.join(ROOT, "results", "_base_members.npz")
    if os.path.exists(cache):
        zz = np.load(cache, allow_pickle=True)
        log("成员概率来自缓存 _base_members.npz")
        return {k: {"val": zz[k + "_val"], "test": zz[k + "_test"]} for k in ("v7", "dino", "pn9")}
    v7, dn, pn = get_v7(), get_dinos(), get_pn()
    m = {"v7": {"val": v7["val"][0], "test": v7["test"][0]},
         "dino": {"val": dn["val"][0], "test": dn["test"][0]},
         "pn9": {"val": pn["val"][0], "test": pn["test"][0]}}
    np.savez_compressed(cache, **{k + "_" + s: m[k][s] for k in m for s in ("val", "test")})
    log("成员概率已缓存到 _base_members.npz")
    return m


def build_mixed(pv_cap, pd_repeat, seed=42):
    src = scan_src(PV, pv_cap)
    n_pv = len(src)
    if os.path.isdir(EXTRA):
        src = src + scan_src(EXTRA, 0)
    tr = scan_split(os.path.join(PD, "train"))
    items = src + tr * pd_repeat
    random.Random(seed).shuffle(items)
    return n_pv, len(src) - n_pv, len(tr), items


def train_one(tag, unfreeze, epochs, lr_head, lr_body, bs, va, vt, head_init, out_json):
    yv = [y for _, y in va]
    yt = [y for _, y in vt]
    bb, _ = load_pn(True)
    for p in bb.parameters():
        p.requires_grad_(False)
    if unfreeze:
        for blk in list(bb.blocks)[-(unfreeze):]:
            for p in blk.parameters():
                p.requires_grad_(True)
    # 按签名决定要不要传 mix_p：`vitmix_mlphead.py` 会把 PatchMeanNet 换成自带 MLP 头的子类，
    # 那个 __init__ 不认这两个参数（10:26 就是因此 EXIT_mlphead=1 的，别再犯）。
    import inspect
    _kw = {}
    try:
        _prm = inspect.signature(PatchMeanNet.__init__).parameters
        if "mix_p" in _prm:
            _kw["mix_p"] = MIX_P
        if "mix_alpha" in _prm:
            _kw["mix_alpha"] = MIX_ALPHA
    except (TypeError, ValueError):
        _kw = {}
    if MIX_P > 0 and "mix_p" not in _kw:
        log("%s: WARN 当前网络不认 mix_p（被替换成 MLP 头版本）→ MixStyle 本次不生效" % tag)
    net = PatchMeanNet(bb, **_kw).to(DEV)
    if head_init is not None:
        net.head.weight.data = torch.as_tensor(head_init[0], device=DEV)
        net.head.bias.data = torch.as_tensor(head_init[1], device=DEV)
    ntrain = sum(1 for p in net.parameters() if p.requires_grad)
    body = [p for p in bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": net.head.parameters(), "lr": lr_head},
                             {"params": body, "lr": lr_body}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    n_pv, n_ex, n_trd, items = build_mixed(600, 3)
    log("%s: 主干=%d block(截断到第%d层) 可训练张量=%d 数据 pv=%d+extra=%d+pdtrain=%d → %d/ep" %
        (tag, len(bb.blocks), LAYER, ntrain, n_pv, n_ex, n_trd, len(items)))
    ckpt = os.path.join(CK, "vitmix_%s.pt" % tag)
    best_v, best_ep, hist = -1.0, 0, []
    ep0 = 1
    # 这台机器今晚把同一份训练杀了三次，每次从第 1 轮重烧。ckpt 里连优化器与调度器一起存，
    # 只要配方逐项相同（解冻数/轮数/两个 lr/batch）就续跑；要强制从头跑设 VITMIX_FRESH=1。
    if os.path.exists(ckpt) and not os.environ.get("VITMIX_FRESH"):
        try:
            k0 = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg_now = [unfreeze, epochs, lr_head, lr_body, bs]
            # 先校验后加载：加载到一半才失败会留下"说是重训其实带着旧权重"的脏状态，
            # 那种结果比不续跑更坏——它会静默污染对照。
            ok = (k0.get("cfg") == cfg_now and "opt" in k0 and "sched" in k0
                  and k0["sched"].get("T_max") == epochs
                  and len(k0["opt"].get("param_groups", [])) == len(opt.state_dict()["param_groups"])
                  and k0["net"].keys() == dict(net.state_dict()).keys())
            if ok:
                net.load_state_dict(k0["net"])
                opt.load_state_dict(k0["opt"])
                sched.load_state_dict(k0["sched"])
                best_v, best_ep = float(k0["val"]), int(k0["ep"])
                ep0 = best_ep + 1
                REP.setdefault("resumed", {})[tag] = {"from_ep": ep0, "best_val": round(best_v, 4)}
                log("%s: 续跑，从 ep%d 开始（已有 best val=%.4f@ep%d）" % (tag, ep0, best_v, best_ep))
            else:
                log("%s: ckpt 不可续跑（cfg %s vs %s，T_max=%s，组数=%d/%d，键数=%d/%d），"
                    "按第 1 轮重训" % (tag, k0.get("cfg"), cfg_now, k0["sched"].get("T_max"),
                                       len(k0["opt"].get("param_groups", [])),
                                       len(opt.state_dict()["param_groups"]),
                                       len(k0.get("net", {})), len(net.state_dict())))
        except Exception as e:
            log("%s: 续跑检查失败（%s: %s），按第 1 轮重训" % (tag, type(e).__name__, str(e)[:80]))
    ep_time = 0.0
    dl = DataLoader(ListDS(items, tf_train()), batch_size=bs, shuffle=True,
                    num_workers=12, drop_last=True, persistent_workers=True)
    for ep in range(ep0, epochs + 1):
        t0 = time.time()
        net.train()
        tot = nb = 0
        while True:
            try:
                for x, y in dl:
                    x, y = x.to(DEV), y.to(DEV)
                    opt.zero_grad(set_to_none=True)
                    if DEV == "npu":
                        with torch.autocast("npu", dtype=torch.bfloat16):
                            loss = lossf(net(x), y).float()
                    else:
                        loss = lossf(net(x), y)
                    loss.backward()
                    nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    tot += float(loss)
                    nb += 1
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and bs > 4:
                    bs //= 2
                    log("%s ep%d OOM → batch=%d 重试" % (tag, ep, bs))
                    dl = DataLoader(ListDS(items, tf_train()), batch_size=bs, shuffle=True,
                                    num_workers=6, drop_last=True)
                    opt.zero_grad(set_to_none=True)
                    tot = nb = 0
                    continue
                raise
            break
        sched.step()
        p = probs(net, va, bs=24)
        v = acc(p, yv)
        ep_time = time.time() - t0
        hist.append({"ep": ep, "loss": round(tot / max(nb, 1), 4), "val": round(v, 4),
                     "sec": int(ep_time)})
        log("%s ep%02d loss=%.4f val=%.4f (%.0fs，预计本配置余 %.0f 分钟)" %
            (tag, ep, tot / max(nb, 1), v, ep_time, ep_time * (epochs - ep) / 60.0))
        if v > best_v:
            best_v, best_ep = v, ep
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "done_ep": ep,
                        "val": round(v, 4), "ep": ep, "tag": tag,
                        "cfg": [unfreeze, epochs, lr_head, lr_body, bs]},
                       ckpt, _use_new_zipfile_serialization=True)
            # 每次 val 提升都把**成员概率**一起落盘：这台机器的 TBE 编译守护进程会被同租户
            # 并发打死（2026-11-01 h_mix 跑完 ep01 就在 ep02 中途没了，只剩 ckpt、没有成员，
            # 4 小时算力等于白花）。选点仍然只用 val，这里算 test 只是为了崩溃时手里有货。
            pvs_now = probs(net, va, bs=24, flip=True)
            pte_now = probs(net, vt, bs=24, flip=True)
            np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_probs_%s.npz" % tag),
                                pv=pvs_now.astype(np.float32), pt=pte_now.astype(np.float32),
                                yv=np.array(yv), yt=np.array(yt))
            log("%s ep%02d 成员概率已落盘 val(flip)=%.4f test(flip)=%.4f" %
                (tag, ep, acc(pvs_now, yv), acc(pte_now, yt)))
            REP["stage"] = tag
            json.dump(REP, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net"])
    log("%s: 回灌 best-val(ep%d val=%.4f) 后评 test" % (tag, ck["ep"], ck["val"]))
    pte = probs(net, vt, bs=24, flip=True)
    pvs = probs(net, va, bs=24, flip=True)
    out = {"tag": tag, "unfreeze": unfreeze, "epochs": epochs, "lr_head": lr_head,
           "lr_body": lr_body, "bs": bs, "n_train_items": len(items),
           "best_val": round(best_v, 4), "best_ep": best_ep,
           "test_bestflip": round(acc(pte, yt), 4),
           "val_bestflip": round(acc(pvs, yv), 4),
           "sec_per_epoch": int(ep_time), "history": hist}
    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_probs_%s.npz" % tag),
                        pv=pvs, pt=pte, yv=np.array(yv), yt=np.array(yt))
    log("%s 完成: best_val=%.4f@ep%d val(flip)=%.4f test(flip)=%.4f  [成员基准 pn9 test=0.7146]" %
        (tag, best_v, best_ep, out["val_bestflip"], out["test_bestflip"]))
    del net, bb, ck
    if DEV == "npu":
        torch.npu.empty_cache()
    return out, {"val": pvs, "test": pte}


def main():
    global PROG, REP, MIX_P
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vitmix_push.json"))
    ap.add_argument("--max-min", type=float, default=540.0)
    ap.add_argument("--plans", default="u4mix,u6mix", help="逗号分隔：h_mix,u4mix,u6mix")
    ap.add_argument("--mix-p", type=float, default=0.0,
                    help=">0 时在第9层 patch token 上做 MixStyle（v7 配方有、ViT 臂原来没有）；"
                         "默认 0=关闭，不改变既有实验行为")
    a = ap.parse_args()
    MIX_P = float(a.mix_p)
    PROG = a.out + ".progress"
    t0 = time.time()
    va, vt = scan_split(os.path.join(PD, "val")), scan_split(os.path.join(PD, "test"))
    yv = [y for _, y in va]
    yt = [y for _, y in vt]
    REP = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": DEV, "size": SIZE,
           "layer": LAYER, "n_val": len(va), "n_test": len(vt), "log": [],
           "protocol": "混合域(PV600/类+pv_extra+PDtrain×3)微调 ViT-B/14；best-val 存盘回灌；"
                       "val 选点；test 单次；融合权重只在 val 搜"}
    log("device=%s val=%d test=%d" % (DEV, len(va), len(vt)))

    # ── 闸门 1：本脚本的截断式主干必须与 fusion_rules.get_pn() 逐样本对齐 ──
    # 注意 get_pn 是 **3 个探针各自 softmax 后再平均**，所以这里也必须按 3 种子平均来比，
    # 否则比的是"单种子 vs 三种子均值"的种子间方差（实测 max|Δp|≈0.23，会误报接线错误）。
    z = np.load(os.path.join(CK, "plantnet9_probe.npz"), allow_pickle=True)
    net0 = PatchMeanNet(load_pn(True)[0]).to(DEV)
    seed_ps = []
    for s in range(int(z["weight"].shape[0])):
        net0.head.weight.data = torch.as_tensor(z["weight"][s], device=DEV)
        net0.head.bias.data = torch.as_tensor(z["bias"][s], device=DEV)
        seed_ps.append(probs(net0, vt, bs=24))
        log("闸门1 seed%d 单探针 test=%.4f" % (s, acc(seed_ps[-1], yt)))
    mine = np.mean(seed_ps, 0)
    del net0
    if DEV == "npu":
        torch.npu.empty_cache()
    base = base_members()
    dmax = float(np.abs(mine - base["pn9"]["test"]).max())
    REP["gate1_trunk_align"] = {"max_abs_dp": round(dmax, 5),
                                "my_test_acc": round(acc(mine, yt), 4),
                                "ref_test_acc": round(acc(base["pn9"]["test"], yt), 4)}
    log("闸门1 主干对齐: max|Δp|=%.5f 我=%.4f vs fusion_rules.get_pn=%.4f（期望 0.7146）" %
        (dmax, REP["gate1_trunk_align"]["my_test_acc"], REP["gate1_trunk_align"]["ref_test_acc"]))
    if dmax > 0.02:
        REP["aborted"] = "gate1"
        json.dump(REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：截断主干与既有成员不一致，先修接线")
        return

    # ── 基线：v7 / dino / pn9 三个既有成员（已验证加载器 + 概率缓存） ──
    mem = {k: dict(v) for k, v in base.items()}
    for k in ("v7", "dino", "pn9"):
        log("成员 %s: val=%.4f test=%.4f" % (k, acc(mem[k]["val"], yv), acc(mem[k]["test"], yt)))
    REP["members"] = {k: {"val": round(acc(mem[k]["val"], yv), 4),
                          "test": round(acc(mem[k]["test"], yt), 4)} for k in mem}
    if abs(acc(mem["pn9"]["test"], yt) - 0.7146) > 0.015 or \
       abs(acc(mem["v7"]["test"], yt) - 0.6903) > 0.015 or \
       abs(acc(mem["dino"]["test"], yt) - 0.6681) > 0.015:
        REP["aborted"] = "gate2_member_repro"
        json.dump(REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：既有成员未复现（见 members），不要在坏地基上涨分")
        return
    base = grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    REP["baseline3"] = {k: v for k, v in base.items() if not k.startswith("_")}
    log("基线三路（val 重搜）: val=%.4f test=%.4f w=%s 并列%d" %
        (base["val"], base["test"], base["weights"], base["n_ties"]))
    json.dump(REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ── 训练计划（轮数按 2026-11-01 实测节拍定：518px ViT-B/14 纯头 1 轮 = 1788s，
    #    解冻 4 block 带反向约 2.5~3 倍 → 每档控制在整夜可完成的墙钟内） ──
    init0 = (z["weight"][0], z["bias"][0])
    ALL = {"h_mix": (0, 5, 1e-3, 0.0, 32), "u4mix": (4, 6, 1e-4, 2e-5, 24),
           "u6mix": (6, 4, 1e-4, 1.2e-5, 16)}
    for tag in a.plans.split(","):
        if (time.time() - t0) / 60.0 > a.max_min:
            log("墙钟预算 %.0f 分钟用尽，跳过 %s" % (a.max_min, tag))
            continue
        uf, ep, lh, lb, bs = ALL[tag]
        run, pr = train_one(tag, uf, ep, lh, lb, bs, va, vt, init0, a.out)
        REP.setdefault("runs", {})[tag] = run
        mem[tag] = pr
        cur = grid_fuse(mem, list(mem), yv, yt)
        three = grid_fuse({k: mem[k] for k in ("v7", "dino", "pn9", tag)},
                          ["v7", "dino", tag], yv, yt)
        d = round((cur["test"] - base["test"]) * 100, 2)
        REP.setdefault("fusion", {})[tag] = {
            "full": {k: v for k, v in cur.items() if not k.startswith("_")},
            "three_with_new": {k: v for k, v in three.items() if not k.startswith("_")},
            "delta_vs_baseline_pp": d,
            "delta_ci95_pp": boot_ci(cur["_ft"], base["_ft"], yt),
            "delta_three_with_new_pp": round((three["test"] - base["test"]) * 100, 2),
            "delta_three_with_new_ci95_pp": boot_ci(three["_ft"], base["_ft"], yt)}
        log("融合（含 %s，%d 成员）: val=%.4f test=%.4f Δ=%.2fpp CI=%s" %
            (tag, len(mem), cur["val"], cur["test"], d,
             REP["fusion"][tag]["delta_ci95_pp"]))
        log("  换血版三路(v7+dino+%s): val=%.4f test=%.4f Δ=%.2fpp CI=%s" %
            (tag, three["val"], three["test"],
             REP["fusion"][tag]["delta_three_with_new_pp"],
             REP["fusion"][tag]["delta_three_with_new_ci95_pp"]))
        json.dump(REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_members.npz"),
                        yv=np.array(yv), yt=np.array(yt),
                        **{("m_" + k + "_" + s): mem[k][s] for k in mem for s in ("val", "test")})
    REP["wall_min"] = round((time.time() - t0) / 60.0, 1)
    REP["done"] = True
    json.dump(REP, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("全部完成，用时 %.0f 分钟" % REP["wall_min"])


if __name__ == "__main__":
    main()
