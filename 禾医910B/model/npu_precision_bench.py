# -*- coding: utf-8 -*-
"""910B 推理精度/吞吐对照: fp32 vs fp16(autocast)。
协议与 eval_safety 一致: pd_v3 test 452, ResNet50 v7, 27 类, 单视图 224。
只做**推理**对照，不训练。输出 JSON 供落账。
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf, CLASSES27
from eval_safety import hr_metrics, pick_device

def build_r50(n_cls):
    from torchvision import models
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n_cls)
    return net

def norm_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            pre = nm + ".0.0."
            if k.startswith(pre):
                k = nm + ".0." + k[len(pre):]; break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        out[k] = v
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default="/home/ma-user/work/new/results/npu_precision_bench.json")
    a = ap.parse_args()

    dev = pick_device()
    print("device:", dev, flush=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    net = build_r50(len(classes))
    missing, _ = net.load_state_dict(norm_keys(ck["model"]), strict=False)
    real_missing = [k for k in missing if "mix" not in k]
    assert not real_missing, real_missing[:3]
    net.eval().to(dev)

    ds = CropSet(os.path.join(a.data, a.split), make_tf(224, False))
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=4, pin_memory=False)
    print("samples:", len(ds), flush=True)

    def run(amp_dtype):
        preds, gts, t0 = [], [], time.time()
        with torch.no_grad():
            for x, y in dl:
                x = x.to(dev)
                if amp_dtype is None:
                    out = net(x)
                else:
                    with torch.autocast(device_type="npu", dtype=amp_dtype):
                        out = net(x)
                preds.append(out.float().argmax(1).cpu().numpy())
                gts.append(y.numpy())
        dt = time.time() - t0
        return np.concatenate(preds), np.concatenate(gts), dt

    # warmup
    with torch.no_grad():
        xb, _ = next(iter(dl)); net(xb.to(dev)); torch.npu.synchronize()

    res = {}
    for name, dt_ in [("fp32", None), ("fp16", torch.float16)]:
        try:
            p, g, secs = run(dt_)
            acc = float((p == g).mean())
            res[name] = {"acc": round(acc, 4), "seconds": round(secs, 2),
                         "ms_per_img": round(secs / len(g) * 1000, 2),
                         "preds_sha": int(p.sum()) }  # 粗指纹
            print(f"{name}: acc={acc:.4f} {secs:.2f}s {secs/len(g)*1000:.2f}ms/img", flush=True)
            res[name + "_preds"] = p
        except Exception as e:
            res[name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{name} FAILED: {e}", flush=True)

    if "fp32" in res and "acc" in res["fp32"] and "fp16" in res and "acc" in res["fp16"]:
        p32, p16 = res.pop("fp32_preds"), res.pop("fp16_preds")
        res["top1_agreement"] = round(float((p32 == p16).mean()), 4)
        res["acc_delta_pp"] = round((res["fp16"]["acc"] - res["fp32"]["acc"]) * 100, 2)
        res["speedup_fp16"] = round(res["fp32"]["seconds"] / res["fp16"]["seconds"], 2)
        print("agreement:", res["top1_agreement"], "delta_pp:", res["acc_delta_pp"],
              "speedup:", res["speedup_fp16"], flush=True)
    res["meta"] = {"device": dev, "ckpt": os.path.basename(a.ckpt), "split": a.split,
                   "n": len(ds), "bs": a.bs, "protocol": "single-view 224, no TTA"}
    json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)

if __name__ == "__main__":
    main()
