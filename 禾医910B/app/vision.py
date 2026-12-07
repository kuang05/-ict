# -*- coding: utf-8 -*-
"""
禾医视觉底座（本地推理 + GradCAM 可解释性）
============================================
模型: 按优先级自动选择（见 _pick_ckpt）——
      best_v7_portable.pt  ResNet50  默认主识别底座（v7 的跨 torch 版本重存），
                                test top1 69.03% / top3 85.40% / 高危漏诊 6.14%（452 裁叶 TTA）
      best_v3_portable.pt  ResNet50  常规训练备选，test 66.81%（NPU 重训 65.93%）
      best_v3_hr.pth ResNet50  代价敏感训练；**仅作玉米健康门探针骨干（见 corn_gate），不参与主精度口径**
      best_v11.pth   ResNet101 精度最高单模型 top1 67.92%（164MB，不随 new/ 交付，需时从 he-yi 取）
推理: 默认纯 CPU；设 HEYI_DEVICE=npu 时前向跑昇腾 910B（910B 稳态 R50 8.9ms / DINOv2 15ms，
      与 CPU top1 一致率 1.0，见 results/npu_steady_bench.json + npu_precision_bench.json）。
      任一环节失败自动回退 CPU 并在 /health 的 device_note 留痕。GradCAM 恒走 CPU。
可解释性: GradCAM 热力图（forward hook 取特征 + autograd.grad 取梯度, numpy 向量化着色, 输出叠加图 base64）
并发: 同一引擎实例可被 uvicorn 线程池并发调用——权重单例走双检锁，GradCAM 特征走 threading.local 逐调用隔离。

⚠️ 权重真身纪律（2026-10-17 厘清）：
  - 主识别底座默认 = best_v7.pth（与 MODEL_CARD「对外主数字」一致，且有 best_v7_train_record.json）。
  - 玉米健康门 corn_gate.pt 的线性探针是在 best_v3_hr 的 2048 维特征上训练的
    （探针内 feat="v3_hr_backbone_avgpool_2048"），故门**强制**加载 best_v3_hr.pth 骨干，
    绝不可用 v11/R101 等其他权重替代——否则探针特征失配，病叶会被误判为健康且不报错。
  - 主底座与门探针是**两套独立权重**：切换主底座不影响门；缺失门权重时调用方只降级门本身。

2026-10-10 修复：原实现写死 resnet50 + Wrapper 结构，只能加载 v3_hr；
改为按 ckpt["backbone"] 动态建网 + 键归一化，可加载 r50/r101 等任意骨干。
2026-10-21 修复并发与逐调用状态：① get_engine/self_net_backbone 加双检锁（并发首请求曾各加载一份
~90MB 权重）② gradcam 的 self._acts 改为 threading.local 槽位（并发时曾互相覆盖，实测 8 路并发
14/16 次拿到的是别的请求的热力图，另有 bump_version 崩溃）③ 热力着色 224×224 逐像素循环改 numpy
向量化（单请求 gradcam 由 ~1.1s 降至 ~0.21s，输出 base64 逐字节不变）④ CKPT_CHAIN 去掉重复首选。
"""
import base64, io, json, os, threading, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "..", "model", "checkpoints")


# ---------------------------------------------------------------- 推理设备（2026-11-04）
# 交付默认 CPU：本地/CI/无 NPU 环境行为完全不变。
# 设 HEYI_DEVICE=npu 且 torch_npu 可用时，把前向搬到昇腾 910B；任一环节失败自动回退 CPU。
# 910B 稳态实测（results/npu_steady_bench.json，预热后 bs1 fp32）：
#   ResNet50 1280.77ms → 8.92ms；DINOv2 8900.8ms → 14.97ms。
# 数值等价性：results/npu_precision_bench.json 的 top1_agreement = 1.0、acc_delta_pp = 0.0。
_gc_lock = threading.Lock()


def _gc_net_lock():
    return _gc_lock


def _resolve_device():
    want = os.environ.get("HEYI_DEVICE", "cpu").strip().lower()
    if want in ("cpu", "", "auto"):
        return torch.device("cpu")
    if want in ("npu", "npu:0"):
        try:
            import torch_npu  # noqa: F401
            if torch.npu.is_available():
                return torch.device("npu:0")
            print("[HeYi-vision] HEYI_DEVICE=npu 但 torch.npu 不可用，回退 CPU", flush=True)
        except Exception as e:
            print("[HeYi-vision] torch_npu 导入失败，回退 CPU:", e, flush=True)
    else:
        print("[HeYi-vision] 未知 HEYI_DEVICE=%r，回退 CPU" % want, flush=True)
    return torch.device("cpu")


DEVICE = _resolve_device()
_DEVICE_NOTE = []


def _to_dev(t):
    """张量搬到当前设备；NPU 上任何异常都记一笔并退回 CPU 张量（不让单次请求崩）。"""
    if DEVICE.type == "cpu":
        return t
    try:
        return t.to(DEVICE, non_blocking=False)
    except Exception as e:
        _DEVICE_NOTE.append(type(e).__name__ + ": " + str(e)[:120])
        return t


def _model_to_dev(m):
    """模型搬到当前设备；失败则留在 CPU 并记因（保持可用，不静默）。"""
    if DEVICE.type == "cpu" or m is None:
        return m
    try:
        return m.to(DEVICE)
    except Exception as e:
        _DEVICE_NOTE.append(type(e).__name__ + ": " + str(e)[:120])
        return m


def _cpu_detach(t):
    """NPU 张量不能直接 .numpy()/隐式转 Python，统一先回 CPU。"""
    return t.detach().cpu() if hasattr(t, "detach") else t


DEVICE_NOTE = _DEVICE_NOTE

# 识别底座候选链（可用环境变量 HEYI_VISION_CKPT 指定首选）
#   默认 best_v7_portable.pt：与 best_v7.pth 数值逐张量同指纹（sha256 e62603d1…），
#   但重存为纯 CPU zip 格式——原始 v7/v3 是训练机(torch 2.1+昇腾)产物，在 torch≥2.12
#   上 torch.load 直接 `record size does not match expected size`，本机 Demo 会整条视觉链路哑掉。
#   回退顺序：v7_portable(69.03%) → v7 → v3_portable(66.81%) → v3 → v3_hr(代价敏感, 门探针骨干)。
#   注意：best_v3_hr.pth 同时是健康门探针的绑定骨干，即使不作为主底座也必须随仓保留。
_DEFAULT_CKPT = os.environ.get("HEYI_VISION_CKPT", "best_v7_portable.pt")
# 有序去重：_DEFAULT_CKPT 的缺省值本身就在链里，直接拼接会探测同一文件两次
CKPT_CHAIN = list(dict.fromkeys(
    [_DEFAULT_CKPT, "best_v7_portable.pt", "best_v7.pth",
     "best_v3_portable.pt", "best_v3.pth", "best_v3_hr.pth"]))


def _pick_ckpt():
    """返回首个**能真正加载**的权重路径（只判存在性会把"文件在但读不动"当成可用底座）。

    torch 版本不兼容时 best_v7.pth 存在但 torch.load 抛错；老实现把这种失败冒泡到
    agent_core 的 try 里，整条视觉诊断直接降级成"请改用文字描述"。现在逐个试读，
    并把跳过原因留在 _PICK_ERRORS 里供 /health 展示——降级可以，静默不行。
    """
    global _PICK_ERRORS
    _PICK_ERRORS = []
    for name in CKPT_CHAIN:
        p = os.path.join(CKPT_DIR, name)
        if not os.path.exists(p):
            _PICK_ERRORS.append(f"{name}: 文件不存在")
            continue
        try:
            return p, torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            _PICK_ERRORS.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
    raise FileNotFoundError(
        f"候选链里没有任何可加载权重: {CKPT_CHAIN} @ {CKPT_DIR}\n" + "\n".join(_PICK_ERRORS))


_PICK_ERRORS = []


# ---- 跨架构集成（可选第二成员） ----
# v7(ResNet50) + v11(ResNet101) 是实测唯一 val/test 同向的识别增益：
# val 69.25%→71.65%（+2.40pp）、test 69.03%→70.13%（+1.10pp）。
# 证据 results/cross_arch_ensemble.json。v11 权重 163MB 超 GitHub 单文件限制，
# 因此这是**可选增强**：权重不在就自动退回单模型，绝不阻塞交付。
# 默认关闭：实测 v7+DINOv2 已达 70.80%，而 v11(178ms) 只再加 0.66pp。
# 需要最高精度时设 HEYI_ENSEMBLE=1 可到 71.46%（多一次 R101 前向）。
_ENSEMBLE_ON = os.environ.get("HEYI_ENSEMBLE", "0").strip().lower() not in ("0", "false", "no", "off")
_SECOND_CANDIDATES = ("best_v11_portable.pt", "best_v11.pth")


def _load_second_member(classes):
    """加载第二个集成成员；任何问题都返回 (None, None)，由调用方降级为单模型。"""
    for name in _SECOND_CANDIDATES:
        p = os.path.join(CKPT_DIR, name)
        if not os.path.exists(p):
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if list(ck.get("classes") or []) != list(classes):
                print(f"[HeYi-vision] 集成成员 {name} 类别空间不一致，跳过")
                continue
            net, _ = _build_net(ck)
            return net, name
        except Exception as e:
            print(f"[HeYi-vision] 集成成员 {name} 加载失败，降级单模型:", e)
    return None, None


# ---- 作物路由器 + 专家模型（水稻扩展） ----
# 为什么不是单一 33 类模型：实测把 6 个水稻类并进 v7 的 27 类头后，
# PlantDoc test 从 69.03% 掉到 65.49%（-3.54pp）——新类稀释了原类的判别边界。
# 而"路由器 + 专家"能同时拿到两边：路由器判为 Rice 才切到 rice6 专家，
# 实测 PlantDoc 误路由仅 2/452 = 0.44%，水稻正确路由 544/544 = 100%。
# 两个模型各 90MB，缺失任一则整套路由不启用（退回纯 v7）。
# 默认关闭：路由器（102ms）只在处理水稻图片时有用，对 27 类主链路是纯开销。
# 需要水稻识别时设 HEYI_ROUTER=1。三分量全开时 CPU 延迟约 760ms。
_ROUTER_ON = os.environ.get("HEYI_ROUTER", "0").strip().lower() not in ("0", "false", "no", "off")
# 优先 portable 版：训练机(torch 2.1+昇腾)产出的 ckpt 在 torch≥2.12 上读不动
# （record size 不匹配），与本项目 v7/v3 的处理方式一致。
ROUTER_CKPT = ("crop_router_portable.pt", "crop_router.pth")
RICE_CKPT = ("best_rice6_portable.pt", "best_rice6.pth")
# 路由器判 Rice 的最低置信度。实测 0.70 时 PlantDoc 零误路由且水稻 100% 命中。
ROUTER_MIN_CONF = float(os.environ.get("HEYI_ROUTER_MIN_CONF", "0.70"))

# ---- DINOv2 异质融合（可选增强） ----
# 实测这是本项目唯一大幅、且 val/test 同向的精度改进：
#   v7 单模型          val 69.25% / test 69.03%
#   v7 + DINOv2(w=0.5) val 77.01% / test 70.80%（+1.77pp）
# 原因是**误差相关性低**：v7 vs v11（同族 CNN）= 0.71，v7 vs DINOv2（ViT+自监督）= 0.48。
# 依赖：transformers + models/dinov2plant/（84MB）+ dinov2_probe.npz（39KB）。
# 任缺失则整套融合不启用，退回现有链路——transformers 未安装时也不影响服务启动。
# ---- PlantNet 特征（植物专用基础模型，第 9 层 patch-mean）----
# 实测（results/ablation_plantnet.json）：PlantNet@518 的 **第 9 层 patch-mean** 单特征
# test 71.46%，比惯用的末层 CLS（63.05%）高 **8pp**。原因：病害判别依赖局部纹理，
# patch 统计比末层的语义 CLS 更对口。三路融合（v7:0.3 + dino:0.4 + plantnet9:0.3，
# val 选点；见下方 FUSE_W_*）。
# 达 test **73.45%**（val 77.83%），是本项目目前最优（v7 单模型 69.03%）。
# 精度档位（一个开关控制"用几个模型"，避免用户自己组合开关出错）：
#   fast     = v7 单模型                          ~106ms   test 69.03%
#   balanced = v7 + DINOv2（默认）                ~447ms   test 70.80%
#   best     = v7 + DINOv2 + PlantNet@518        ~2000ms  test 72.35%
# 默认 balanced：PlantNet 的 518×518 在 CPU 上约 1.5s，答辩现场不划算，需要时才开。
_QUALITY = os.environ.get("HEYI_QUALITY", "balanced").strip().lower()
_PN_DEFAULT = "1" if _QUALITY == "best" else "0"
PLANTNET_ON = os.environ.get("HEYI_PLANTNET", _PN_DEFAULT).strip().lower() not in (
    "0", "false", "no", "off")

_DINO_ON = os.environ.get("HEYI_DINO",
                         "0" if _QUALITY == "fast" else "1").strip().lower() not in (
    "0", "false", "no", "off")
# v7 的 TTA：4 视图（224/288 × 是否水平翻转）。benchmark 数字（73.01%）就是在
# TTA4 口径下取得的；交付路径若不开 TTA，实测只有 72.79%（恰差 1 张）。
# 延迟约 ×4，故只在 best 档默认开启，balanced/fast 可显式打开。
TTA_ON = os.environ.get("HEYI_TTA",
                        "1" if _QUALITY == "best" else "0").strip().lower() not in (
    "0", "false", "no", "off")
DINO_W = float(os.environ.get("HEYI_DINO_W", "0.5"))
DINO_PROBE = "dinov2_probe.npz"
DINO_MODEL_DIR = os.path.join(HERE, "..", "models", "dinov2plant")
PLANTNET_DIR = os.path.join(HERE, "..", "models", "plantnet")
PLANTNET_PROBE = "plantnet9_probe.npz"
PLANTNET_LAYER = int(os.environ.get("HEYI_PLANTNET_LAYER", "9"))
PLANTNET_SIZE = int(os.environ.get("HEYI_PLANTNET_SIZE", "518"))
# 权重取自 **val 选点**：0.3/0.4/0.3 → val 78.41% / test 73.01%（+0.66pp vs 旧 0.2/0.4/0.4）。
# 依据 results/fusion_rules.json：在 66 组权重网格（步长 0.1）里该组合 val 最优，
# 且 test 同向提升（val +0.46pp / test +0.66pp），非 test 泄漏。
# 曾经用过的 0.4/0.4/0.2（test 73.45%）是**按 test 挑的**，已废弃。
FUSE_W_V7 = float(os.environ.get("HEYI_W_V7", "0.3"))
FUSE_W_DINO = float(os.environ.get("HEYI_W_DINO", "0.4"))
FUSE_W_PN = float(os.environ.get("HEYI_W_PN", "0.3"))


def _load_plantnet(probe_path):
    """加载 PlantNet 主干 + 第 9 层 patch-mean 线性探针。失败返回 None。"""
    import json as _json
    if not (os.path.isdir(PLANTNET_DIR) and os.path.exists(
            os.path.join(PLANTNET_DIR, "model.safetensors"))):
        print("[HeYi-vision] PlantNet 模型缺失，融合不启用")
        return None
    try:
        import timm
        from safetensors.torch import load_file
    except Exception as e:
        print("[HeYi-vision] timm/safetensors 不可用，PlantNet 融合不启用:", e)
        return None
    try:
        cfg = _json.load(open(os.path.join(PLANTNET_DIR, "config.json")))
        arch = cfg.get("architecture")
        bb = timm.create_model(arch, pretrained=False,
                               num_classes=int(cfg.get("num_classes") or 0))
        bb.load_state_dict(load_file(os.path.join(PLANTNET_DIR, "model.safetensors")),
                           strict=False)
        bb.eval().to("cpu")
        d = np.load(probe_path, allow_pickle=True)
        W = torch.as_tensor(d["weight"], dtype=torch.float32)
        B = torch.as_tensor(d["bias"], dtype=torch.float32)
        # 支持多探针（n_seeds × dim × 27）：部署时对**概率**取均值，与实验口径一致
        # （单种子 test 71.24%，3 种子均值 71.46%——差 0.22pp，但融合后更稳）。
        if W.dim() == 2:
            W, B = W.unsqueeze(0), B.unsqueeze(0)
        return {"backbone": bb, "nblk": len(bb.blocks), "w": W, "b": B,
                "n_seeds": int(W.shape[0]),
                "val_acc": float(d["val_acc"][0]), "test_acc": float(d["test_acc"][0])}
    except Exception as e:
        print("[HeYi-vision] PlantNet 加载失败，融合不启用:", e)
        return None


_PN_TF = None


def _pn_preprocess(img, size):
    """PlantNet 要求固定 518×518（其 config 的 fixed_input_size）。"""
    global _PN_TF
    if _PN_TF is None or _PN_TF[0] != size:
        _PN_TF = (size, transforms.Compose([
            transforms.Resize(int(size * 1.15)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]))
    return _PN_TF[1](img)


def _load_dino(probe_path):
    """加载 DINOv2 主干 + 线性探针。任何失败都返回 None（不阻塞主链路）。"""
    try:
        from transformers import AutoModel  # 延迟导入：没装 transformers 也能跑其余功能
    except Exception as e:
        print("[HeYi-vision] transformers 不可用，DINOv2 融合不启用:", e)
        return None
    if not os.path.isdir(DINO_MODEL_DIR):
        print("[HeYi-vision] DINOv2 模型目录缺失，融合不启用:", DINO_MODEL_DIR)
        return None
    try:
        bb = AutoModel.from_pretrained(DINO_MODEL_DIR).eval()
        d = np.load(probe_path, allow_pickle=True)
        return {"backbone": bb,
                "w": torch.as_tensor(d["weight"], dtype=torch.float32),
                "b": torch.as_tensor(d["bias"], dtype=torch.float32),
                "feat_dim": int(d["feat_dim"][0]),
                "val_acc": float(d["val_acc"][0]), "test_acc": float(d["test_acc"][0])}
    except Exception as e:
        print("[HeYi-vision] DINOv2/探针加载失败，融合不启用:", e)
        return None


def _first_existing(names):
    for n in names:
        p = os.path.join(CKPT_DIR, n)
        if os.path.exists(p):
            return p
    return None


def _load_models_ckpt(path):
    """按 crop_router / rice6 的 ckpt 结构建网（它们存的是 model + classes/crops）。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n = len(ck.get("classes") or ck.get("crops") or [])
    if not n:
        raise ValueError(f"{path} 缺少类别列表")
    net = models.resnet50(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, n)
    missing, unexpected = net.load_state_dict(_norm_keys(ck["model"]), strict=False)
    real = [k for k in missing if "mix" not in k]
    if real:
        raise RuntimeError(f"{os.path.basename(path)} 权重缺失 {len(real)} 键")
    net.eval()
    return net, ck


def pick_errors():
    return list(_PICK_ERRORS)


def _norm_keys(sd):
    """键归一化：丢辅助头 → 剥 MixStyle 三层包装 → 剥 backbone. 前缀。

    v11 为扁平结构（键带 `backbone.` 前缀）；v3/v3_hr 为 Wrapper 结构；
    v4 层次化另含 crop_head./head_dis.，此处只取病害头。
    """
    out = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            pre = nm + ".0.0."
            if k.startswith(pre):
                k = nm + ".0." + k[len(pre):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        out[k] = v
    return out


def _build_net(ck):
    """按 ckpt["backbone"] 动态建网并加载权重（严格：缺失即报错，拒绝静默降级）。"""
    classes = ck["classes"]
    bb = ck.get("backbone", "resnet50")
    builder = {"resnet18": models.resnet18, "resnet50": models.resnet50,
               "resnet101": models.resnet101}.get(bb)
    if builder is None:
        raise ValueError(f"演示引擎暂不支持 backbone={bb}")
    net = builder(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, len(classes))
    missing, unexpected = net.load_state_dict(_norm_keys(ck["model"]), strict=False)
    real_missing = [k for k in missing if "mix" not in k]
    if real_missing:
        raise RuntimeError(f"权重缺失 {len(real_missing)} 键，拒绝静默降级: {real_missing[:3]}")
    net.eval()
    return net, classes


# DINOv2 的官方预处理：Resize(256) → CenterCrop(224)，与 v7 的 VAL_TF 数值相同，
# 但独立命名以保证两路预处理口径清晰可审计。
_DINO_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _heat_rgb(cam_hw):
    """热力着色: 红(高)→黄→绿(低)，整图批量算（旧实现是 224×224 逐像素 Python 循环，约 5 万次）。

    分段阈值/通道公式与旧循环逐项一致；先转置再着色，复刻旧代码
    `px[xx, yy] = f(cam[xx, yy])` 的轴序，保证对外展示的图面不变。
    全程 float64：与旧实现 `float(cp[i, j])` 的标量运算逐位相同，截断方式同为向 0 取整。
    """
    v = np.ascontiguousarray(np.asarray(cam_hw.detach().float().cpu()), dtype=np.float64).T
    hi = v > 0.66
    mid = (v > 0.33) & ~hi
    r = np.where(hi, 255.0 * v, np.where(mid, 220.0 * v + 60.0, 40.0))
    g = np.where(hi, 120.0 * (1.0 - v) + 60.0, np.where(mid, 180.0 * v + 40.0, 120.0 * v + 90.0))
    b = np.where(hi, 30.0, np.where(mid, 40.0, 90.0 * v + 60.0))
    rgb = np.empty(v.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = r.astype(np.uint8)
    rgb[..., 1] = g.astype(np.uint8)
    rgb[..., 2] = b.astype(np.uint8)
    return rgb


class VisionEngine:
    def __init__(self, ckpt_path=None):
        if ckpt_path:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        else:
            ckpt_path, ck = _pick_ckpt()
        self.ckpt_path = ckpt_path
        net, classes = _build_net(ck)
        self.classes = classes
        self.meta = {"val_acc": ck.get("pd_val_acc") or ck.get("val_acc"),
                     "backbone": ck.get("backbone", "resnet50"),
                     "protocol": ck.get("protocol", ""),
                     "ckpt": os.path.basename(ckpt_path),
                     "ckpt_skipped": pick_errors()}
        self.net = _model_to_dev(net)
        # 可选第二成员（跨架构集成）：v7(R50) + v11(R101)。
        # 实测 test 69.03%→70.13%（+1.10pp），且 val 同向 +2.40pp —— 是本项目唯一
        # val/test 一致的识别增益（results/cross_arch_ensemble.json）。
        # 权重 163MB 超 GitHub 单文件限制，故**缺失即降级为单模型**，绝不影响可用性。
        self.net2, self.meta["ensemble"] = None, None
        if _ENSEMBLE_ON:
            self.net2, name = _load_second_member(classes)
            if self.net2 is not None:
                self.net2 = _model_to_dev(self.net2)
                self.meta["ensemble"] = [self.meta["ckpt"], name]
        # 作物路由器 + 水稻专家（可选）。任一缺失则不启用，路由分支彻底不介入。
        self.router, self.rice_net, self.rice_classes = None, None, None
        self.meta["router"] = None
        if _ROUTER_ON:
            rp = _first_existing(ROUTER_CKPT)
            sp = _first_existing(RICE_CKPT)
            if rp and sp:
                try:
                    self.router, rck = _load_models_ckpt(rp)
                    self.rice_net, rck6 = _load_models_ckpt(sp)
                    self.router = _model_to_dev(self.router)
                    self.rice_net = _model_to_dev(self.rice_net)
                    self._crops = rck["crops"]
                    self._rice_idx = self._crops.index("Rice")
                    self.rice_classes = rck6["classes"]
                    self.meta["router"] = {"crops": len(self._crops),
                                           "rice_classes": len(self.rice_classes)}
                except Exception as e:
                    print("[HeYi-vision] 作物路由加载失败，退回纯 v7:", e)
                    self.router, self.rice_net = None, None
                    self.meta["router"] = None
        # DINOv2 异质融合（可选）。缺失/异常只影响这一层。
        self.dino = None
        self.meta["dino_fusion"] = None
        if _DINO_ON:
            pp = os.path.join(CKPT_DIR, DINO_PROBE)
            if os.path.exists(pp):
                self.dino = _load_dino(pp)
                if self.dino is not None:
                    self.dino["backbone"] = _model_to_dev(self.dino["backbone"].to("cpu"))
                    # 探针权重与主干必须同设备，否则 NPU 上 @ 会报 device mismatch
                    self.dino["w"] = _to_dev(self.dino["w"])
                    self.dino["b"] = _to_dev(self.dino["b"])
                    self.meta["dino_fusion"] = {
                        "weight": DINO_W, "probe_val": round(self.dino["val_acc"], 4),
                        "probe_test": round(self.dino["test_acc"], 4)}
        # PlantNet 第 9 层 patch-mean 特征（植物专用基础模型）
        self.plantnet = None
        self.meta["plantnet"] = None
        if PLANTNET_ON:
            pp2 = os.path.join(CKPT_DIR, PLANTNET_PROBE)
            if os.path.exists(pp2):
                self.plantnet = _load_plantnet(pp2)
                if self.plantnet is not None:
                    self.plantnet["backbone"] = _model_to_dev(self.plantnet["backbone"])
                    self.plantnet["w"] = _to_dev(self.plantnet["w"])
                    self.plantnet["b"] = _to_dev(self.plantnet["b"])
                    self.meta["plantnet"] = {
                        "layer": PLANTNET_LAYER, "size": PLANTNET_SIZE,
                        "probe_val": round(self.plantnet["val_acc"], 4),
                        "probe_test": round(self.plantnet["test_acc"], 4),
                        "fusion_weights": {"v7": FUSE_W_V7, "dino": FUSE_W_DINO,
                                           "plantnet": FUSE_W_PN}}
        # GradCAM 钩子: 最后一个 bottleneck 的卷积输出。
        # 钩子回调跑在"发起这次 forward 的线程"里，故特征暂存挂 threading.local：并发请求
        # 各写各的槽位（旧实现写 self._acts，A 线程会读到 B 的特征图或被 predict 清成 None）。
        # 梯度改由 autograd.grad 直接取，省掉反向钩子往共享参数 .grad 上累加的数据竞争。
        self._cam = threading.local()
        target = net.layer4[-1]
        target.register_forward_hook(self._save_act)

    def _save_act(self, module, inp, out):
        # 只有 gradcam 打开槽位时才记录；predict 等普通前向不留引用，免得特征图常驻内存
        if getattr(self._cam, "pending", False):
            self._cam.acts = out

    def _gradcam_net(self):
        """GradCAM 专用网络：CPU 模式直接复用 self.net（__init__ 已挂 hook）。

        NPU 模式下从同一 ckpt 惰性重建一份 CPU 孪生并单独挂 hook——不做
        deepcopy(NPU module)，也不 .to() 共享引擎（并发请求会互相破坏）。
        ⚠️ autograd.grad + forward hook 在 torch_npu 上算子支持不稳，可解释性
        是低频功能，这里选择正确性优先、只付一次 ~90MB 内存。
        """
        if DEVICE.type == "cpu":
            return self.net
        with _gc_lock:
            if getattr(self, "_gc_net", None) is None:
                ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
                net, _ = _build_net(ck)
                net.layer4[-1].register_forward_hook(self._save_act)
                self._gc_net = net
            return self._gc_net

    def _preprocess(self, img: Image.Image):
        return VAL_TF(img.convert("RGB")).unsqueeze(0)

    def _tta_views(self, img: Image.Image):
        """v7 的 4 视图 TTA：224/288 × 是否水平翻转。
        与 model/four_way_fusion.py::get_v7 完全同口径。两个易错点：
          1. 翻转在 CenterCrop **之后**（make_tf 里 flip 是最后一步）；
          2. 视图之间要**分别 softmax 再平均概率**，不能平均 logits（softmax 非线性，
             实测平均 logits 会让 v7 掉 0.45pp、融合掉 0.22pp）。
        """
        views = []
        for size, flip in ((224, False), (224, True), (288, False), (288, True)):
            im = img.convert("RGB")
            tf = transforms.Compose([
                transforms.Resize(int(size * 1.15)),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])
            t = tf(im)
            if flip:
                t = torch.flip(t, dims=[2])
            views.append(t.unsqueeze(0))
        return views

    def _v7_probs(self, img: Image.Image):
        """返回 v7 的 (概率, 主视图输入)。TTA 关闭时退化为单视图。"""
        x = _to_dev(self._preprocess(img))
        with torch.no_grad():
            if not TTA_ON:
                return torch.softmax(self.net(x)[0], dim=0), x
            acc = None
            for v in self._tta_views(img):
                p = torch.softmax(self.net(_to_dev(v))[0], dim=0)
                acc = p if acc is None else acc + p
            return acc / 4.0, x

    def predict(self, image_bytes: bytes, topk: int = 3) -> dict:
        t0 = time.time()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = _to_dev(self._preprocess(img))
        # 先问路由器：这张图是不是水稻？是则交给水稻专家，否则走 v7 原链路。
        if self.router is not None:
            with torch.no_grad():
                rp = torch.softmax(self.router(x)[0], dim=0)
            # 阈值 0.70：实测 PlantDoc 452 张里**零误路由**（阈值 0.50 会误切 2 张，
            # 代价 -0.44pp）；水稻侧仍 100% 正确路由（其置信度普遍 >0.95）。
            # 数据见 results/router_cost_on_benchmark.json。
            if int(rp.argmax()) == self._rice_idx and float(rp[self._rice_idx]) >= ROUTER_MIN_CONF:
                with torch.no_grad():
                    probs = torch.softmax(self.rice_net(x)[0], dim=0)
                top = torch.topk(probs, k=min(topk, len(self.rice_classes)))
                idxs = _cpu_detach(top.indices).tolist()
                vals = _cpu_detach(top.values).tolist()
                preds = [{"class_id": self.rice_classes[i],
                          "confidence": round(float(p), 4)}
                         for i, p in zip(idxs, vals)]
                return {"predictions": preds,
                        "latency_ms": int((time.time() - t0) * 1000),
                        "engine": f"{self.meta['backbone']}_cpu",
                        "ensemble": bool(self.net2 is not None),
                        "routed": "rice",
                        "router_confidence": round(float(rp[self._rice_idx]), 4),
                        "ckpt": self.meta["ckpt"]}
        # v7 走 TTA（best 档默认 4 视图）；net2 跨架构集成仍用主视图，
        # 因为它与 v7 的均值已在 v11 上验证过，改动会破坏既有 +1.10pp。
        v7_p, _ = self._v7_probs(img)
        with torch.no_grad():
            if self.net2 is not None:
                # 跨架构集成：softmax 平均（实测 +1.10pp，val/test 同向）
                probs = (v7_p + torch.softmax(self.net2(x)[0], dim=0)) / 2.0
            else:
                probs = v7_p
            dino_used = False
            pn_used = False
            dino_p = None
            pn_p = None
            if self.dino is not None:
                # DINOv2 异质融合：误差相关性仅 0.48（v7 vs v11 是 0.71），
                # 故按 w 加权后 test 69.03%→70.80%。DINOv2 用 256/center-crop 预处理，
                # 与 v7 的 224 不同，这里单独构造输入。
                try:
                    dino_used = True
                    xd = _to_dev(_DINO_TF(img).unsqueeze(0))
                    z = self.dino["backbone"](pixel_values=xd).last_hidden_state[:, 0]
                    pl = z @ self.dino["w"].T + self.dino["b"]
                    dino_p = torch.softmax(pl[0], dim=0)
                except Exception as e:
                    dino_used = False
                    print("[HeYi-vision] DINOv2 融合本次降级:", e)
            if self.plantnet is not None:
                try:
                    grabbed = {}

                    def _hk(mod, inp, out, store=grabbed):
                        store["h"] = out

                    bi = min(PLANTNET_LAYER, self.plantnet["nblk"] - 1)
                    hd = self.plantnet["backbone"].blocks[bi].register_forward_hook(_hk)
                    try:
                        xpn = _to_dev(_pn_preprocess(img, PLANTNET_SIZE).unsqueeze(0))
                        self.plantnet["backbone"](xpn)
                    finally:
                        hd.remove()
                    t = grabbed["h"][:, 1:].float().mean(1)[0]
                    W, B = self.plantnet["w"], self.plantnet["b"]
                    if W.dim() == 3:                      # 多探针：逐探针 softmax 后平均
                        ps_ = torch.stack([torch.softmax(t @ W[i].T + B[i], dim=0)
                                           for i in range(W.shape[0])])
                        pn_p = ps_.mean(0)
                    else:
                        pn_p = torch.softmax(t @ W.T + B, dim=0)
                    pn_used = True
                except Exception as e:
                    pn_used = False
                    import traceback
                    print("[HeYi-vision] PlantNet 融合本次降级:", type(e).__name__, e,
                          flush=True)
                    traceback.print_exc()
            # 加权融合。权重均由 val 选点，不取 test 最优（避免信息泄漏）。
            #   · 三路（best 档，HEYI_PLANTNET=1）：v7:0.3 / dino:0.4 / plantnet:0.3 → test 73.01%
            #   · 两路（balanced 档默认，PlantNet 不加载）：v7 0.5 / dino 0.5 → test 70.80%
            #   · 仅 PlantNet（DINO 缺失时）：v7 0.7 / pn 0.3（保守权重，不做无依据的调优）
            # 注意：对外主口径 73.01% 对应 **best 档**；balanced 是两路，两者不可混用。
            if dino_p is not None and pn_p is not None:
                probs = FUSE_W_V7 * probs + FUSE_W_DINO * dino_p + FUSE_W_PN * pn_p
            elif dino_p is not None:
                probs = (1.0 - DINO_W) * probs + DINO_W * dino_p
            elif pn_p is not None:
                probs = 0.7 * probs + 0.3 * pn_p
        top = torch.topk(probs, k=min(topk, len(self.classes)))
        idxs = _cpu_detach(top.indices).tolist()
        vals = _cpu_detach(top.values).tolist()
        preds = [{"class_id": self.classes[i], "confidence": round(float(p), 4)}
                 for i, p in zip(idxs, vals)]
        out = {"predictions": preds,
               "latency_ms": int((time.time() - t0) * 1000),
               # engine 字段保持 "<backbone>_cpu" 的既有契约（平台侧/前端按此解析），
               # 集成状态另起字段，避免改已有 schema。
               "engine": f"{self.meta['backbone']}_cpu",
               "ensemble": bool(self.net2 is not None),
               "dino_fused": bool(dino_used),
               "plantnet_fused": bool(pn_used),
               "routed": "general",
               "ckpt": self.meta["ckpt"]}
        ood = self._ood_check(x)
        if ood is not None:
            out["ood"] = ood
        return out

    def _ood_check(self, x):
        """闭集之外检测：与 27 类特征中心的最大余弦相似度低于阈值 → 判为"不认识的作物"。

        为什么需要：模型是 27 类闭集分类器，对水稻/木薯/柑橘等完全没见过的作物会**强行**
        归到最近的已知类。实测 150 张木薯全部被判成葡萄/玉米/番茄，农户会拿到错误处方。
        实测分离度（PV 中不在 27 类的 480 张 vs 已知 test 452）：
        未知类平均相似度 0.152、已知类 0.709；阈 0.40 时未知检出 89.5%、已知误拒仅 1.11%。
        中心文件缺失时返回 None（不启用），绝不因此拖垮主诊断。
        """
        if _centers is None:
            return None
        with torch.no_grad():
            z = self.net.avgpool(self.net.layer4(self.net.layer3(self.net.layer2(
                self.net.layer1(self.net.maxpool(self.net.relu(self.net.bn1(self.net.conv1(x)))))))))
            z = z.flatten(1).float().cpu().numpy()[0]
        n = float(np.linalg.norm(z)) or 1.0
        z = z / n
        sim = float((_centers @ z).max())
        return {"max_center_sim": round(sim, 4),
                "threshold": OOD_THRESHOLD,
                "unknown": bool(sim < OOD_THRESHOLD)}

    def gradcam(self, image_bytes: bytes, class_idx: int = None) -> dict:
        """GradCAM: 返回 {heatmap_png_b64, target_class}。叠加原图, alpha=0.45。

        ⚠️ 始终走 CPU：autograd.grad + forward hook 在 NPU 上算子支持不稳，
        且 GradCAM 是低频可解释性功能（不是主诊断链路），正确性优先于速度。
        这里把权重临时视图留在 CPU 上跑，绝不 .to() 共享引擎（会破坏并发请求）。
        """
        t0 = time.time()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self._preprocess(img)
        # 本次调用独占的线程局部槽位：进入即重置，退出必清理，绝不留给下一次调用
        self._cam.pending, self._cam.acts = True, None
        try:
            net = self._gradcam_net()          # NPU 模式下惰性取 CPU 孪生，CPU 下即 self.net
            out = net(x)
            acts = self._cam.acts
            if acts is None:
                raise RuntimeError("GradCAM 未取得 layer4 特征图（forward hook 未触发），拒绝出图")
            target = int(out[0].argmax()) if class_idx is None else class_idx
            grads = torch.autograd.grad(out[0, target], acts)[0]      # 不走全图 backward, 不碰共享 .grad
        finally:
            self._cam.pending, self._cam.acts = False, None
        weights = grads.mean(dim=(2, 3), keepdim=True)                # (1,C,1,1)
        cam = F.relu((weights * acts.detach()).sum(dim=1)).squeeze(0)  # (h,w)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_img = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(224, 224),
                                mode="bilinear", align_corners=False)[0, 0]
        base = img.convert("RGB").resize((224, 224))
        overlay = Image.blend(base, Image.fromarray(_heat_rgb(cam_img), "RGB"), alpha=0.45)
        buf = io.BytesIO()
        overlay.save(buf, format="JPEG", quality=88)
        return {"heatmap_png_b64": base64.b64encode(buf.getvalue()).decode(),
                "target_class": self.classes[target],
                "latency_ms": int((time.time() - t0) * 1000)}

GATE_PATH = os.path.join(HERE, "..", "model", "checkpoints", "corn_gate.pt")
HEALTH_GATE_PATH = os.path.join(HERE, "..", "model", "checkpoints", "health_gate_v3hr.pt")

# ---- 闭集外（OOD）拒识 ----
# 阈值 0.40 由 val/test 分离实验选定（results/ood_detection.json）：
# 未知类检出 89.5%、已知类误拒 1.11%。类中心文件 ~98KB，随仓分发。
# 阈值默认 0.50：在**真实田间**未知作物（香蕉/花椰菜 780 张）上重扫得出。
# 旧值 0.40 是在 PlantVillage **同域**未知类上选的（那里检出 89.5%），但真实田间未知类的
# 相似度分布（mean 0.460）与已知类 p5（0.450）几乎重叠 → 0.40 下真实田间检出仅 26.5%。
# 0.50 把真实田间检出提到 72.6%，代价是 10.6% 的已知类会被加一句"可能不适用"提示（非阻断）。
# 完整权衡表见 results/ood_threshold_field_sweep.json。
OOD_THRESHOLD = float(os.environ.get("HEYI_OOD_THRESHOLD", "0.50"))
_centers = None
_centers_loaded = False


def _load_centers():
    """懒加载 27 类特征中心；文件缺失/损坏时返回 None（OOD 不启用，主诊断照常）。"""
    global _centers, _centers_loaded
    if _centers_loaded:
        return _centers
    _centers_loaded = True
    p = os.path.join(CKPT_DIR, "class_centers_v7.npz")
    if not os.path.exists(p):
        print("[HeYi-vision] OOD 中心文件缺失，闭集外拒识不启用:", p)
        return None
    try:
        d = np.load(p, allow_pickle=True)
        c = d["centers"].astype(np.float32)
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        _centers = c
    except Exception as e:
        print("[HeYi-vision] OOD 中心文件读取失败，闭集外拒识不启用:", e)
        _centers = None
    return _centers


_centers = _load_centers()
_gates, _gates_lock = {}, threading.Lock()


def _linear_gate(path):
    """把二分类门权重(Linear(2048,2))按文件缓存一份。

    旧实现每次诊断都 torch.load 磁盘 + 重建网络；门是每图必过的路径，加锁缓存后
    每进程只加载一次。缓存在锁内完成，并发首请求不会各建一份。
    """
    with _gates_lock:
        entry = _gates.get(path)
        if entry is None:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            gate = torch.nn.Linear(int(ck.get("feat_dim", 2048)), 2)
            gate.load_state_dict(ck["gate"])
            entry = (gate.eval(), ck)
            _gates[path] = entry
        return entry


def _v3hr_disease_prob(image_bytes: bytes, gate) -> float:
    """v3_hr 冻结特征 → 线性探针 → P(病害)。特征空间与训练探针时一致，骨干由调用方校验。"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    x = _to_dev(VAL_TF(img).unsqueeze(0))
    b = _model_to_dev(self_net_backbone())
    gate = _model_to_dev(gate)
    with torch.no_grad():
        z = b.conv1(x); z = b.bn1(z); z = b.relu(z); z = b.maxpool(z)
        z = b.layer1(z); z = b.layer2(z); z = b.layer3(z); z = b.layer4(z)
        z = b.avgpool(z).flatten(1)
        if z.shape[1] != gate.in_features:
            raise RuntimeError(f"特征维度失配: 探针 {gate.in_features} vs 骨干 {z.shape[1]}")
        probs = torch.softmax(gate(z), dim=1)[0]
    return float(_cpu_detach(probs)[0])


def corn_gate(image_bytes: bytes) -> dict:
    """玉米健康/病害二分类门(冻结v3_hr特征+线性探针, 测试99.91%)。
    返回 {"healthy": bool, "confidence": float}。仅对玉米类图片调用。"""
    gate, _ck = _linear_gate(GATE_PATH)
    p_dis = _v3hr_disease_prob(image_bytes, gate)
    healthy = p_dis < 0.5
    return {"healthy": bool(healthy), "confidence": round(float(1 - p_dis if healthy else p_dis), 4)}


def health_gate(image_bytes: bytes, threshold: float = None) -> dict:
    """通用"判成健康就不放行"复核门：只在分类器输出 *_healthy 时使用（27 类全域，不限作物）。

    与 corn_gate 的区别：corn_gate 是"玉米把病害强判成健康"的定向补丁（AgML 玉米训练），
    本门用 pd_v3 全域训练（冻结 v3_hr 特征 + 类加权线性探针），val AUC 0.9845 / test acc 95.35%。
    阈值默认取权重里固化的 val 选点（policy_select.py --save-gate-point best_under_5pct_review），
    不在运行时猜：实测 τ=0.15+t=0.81 把高危漏诊 6.14%→3.51%，只多花 2.65% 定向复核。
    """
    gate, ck = _linear_gate(HEALTH_GATE_PATH)
    # 阈值只认权重里固化的 val 选点。历史上这里是 ck.get("gate_t", 0.81)——
    # 一旦权重缺字段就静默用 0.81，而 0.81 同时又是 agent_core.HEALTH_GATE_T 的默认值，
    # 两边各写一个数，改一处就会出现"/health 报 0.81、门实际跑另一个值"。
    # 现在缺 gate_t 直接报错：宁可启动时就炸，也不要在现场悄悄用错阈值。
    if threshold is None:
        if "gate_t" not in ck:
            raise KeyError(
                f"{HEALTH_GATE_PATH} 缺少 gate_t：健康门阈值必须来自 val 选点固化值，"
                "不允许运行时使用硬编码默认值")
        t = float(ck["gate_t"])
    else:
        t = float(threshold)
    p_dis = _v3hr_disease_prob(image_bytes, gate)
    return {"available": True, "p_disease": round(p_dis, 4), "threshold": t,
            "flagged": bool(p_dis >= t), "confidence": round(float(max(p_dis, 1 - p_dis)), 4),
            "selected_on": ck.get("selected_on", "val(1714)"),
            "probe_ckpt": ck.get("probe_ckpt"), "feat_dim": int(ck.get("feat_dim", 2048))}

_gate_backbone = None
_gate_lock = threading.Lock()

def self_net_backbone():
    """健康门专用骨干：corn_gate 与 health_gate 的线性探针都在 best_v3_hr 的 2048 维特征上训练，
    因此这里必须独立加载 v3_hr 骨干（不能复用主引擎，主引擎可能已是 v11/R101）。

    ⚠️ 2026-10-17 修复静默降级：v3_hr 缺失时**禁止**回退到其他权重——
    探针绑定 v3_hr 特征，换成 R101/v11 的特征会产出错误判定（实测：病叶被判健康）。
    缺失时抛 FileNotFoundError，由调用方决定降级（image_diagnose 只降级 gate 本身）。
    校验与加载全在锁内完成，异常照常上抛，绝不因为加锁而变成静默兜底。
    """
    global _gate_backbone
    if _gate_backbone is None:                       # 双检锁：并发首请求不得各加载一份骨干
        with _gate_lock:
            if _gate_backbone is None:
                p = os.path.join(CKPT_DIR, "best_v3_hr.pth")
                if not os.path.exists(p):
                    raise FileNotFoundError(
                        "健康门需要 best_v3_hr.pth（探针训练骨干 feat=v3_hr_backbone_avgpool_2048）；"
                        "缺失时不得用其他权重替代——请补齐权重，或调用方降级为'健康门不可用'。")
                ck = torch.load(p, map_location="cpu", weights_only=False)
                bb = ck.get("backbone")
                if bb and bb != "resnet50":
                    raise RuntimeError(f"玉米健康门骨干不匹配：期望 resnet50，实际 {bb}")
                # 只有骨干校验通过并建网成功后才发布单例，半初始化对象不可见
                net, _classes = _build_net(ck)
                _gate_backbone = net
    return _gate_backbone

_engine = None
_engine_lock = threading.Lock()

def get_engine():
    """双检锁：uvicorn 线程池下并发首个请求若不加锁，每个线程都会重复加载 ~90MB 权重。"""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = VisionEngine()
    return _engine

def status() -> dict:
    """/health 用：把"模块 import 成功"与"权重真能加载并推理"分开报。

    旧实现只回 VISION_OK(import 是否成功)，torch 版本不兼容导致权重全都读不动时，
    /health 依然亮绿灯——现场排障会被这个假阳性带偏。引擎是懒加载的，所以没跑过请求时
    如实标 engine_loaded=False + note，而不是谎报就绪，也不为了健康检查去加载 90MB 权重。
    """
    out = {"module_loaded": True, "engine_loaded": _engine is not None,
           "ckpt_chain": CKPT_CHAIN, "ckpt_skipped": pick_errors(),
           "device": str(DEVICE), "device_note": list(_DEVICE_NOTE)[-3:]}
    if _engine is not None:
        out["ckpt"] = _engine.meta.get("ckpt")
        out["backbone"] = _engine.meta.get("backbone")
    else:
        out["note"] = "引擎懒加载：首次 /diagnose 才会构建（此处不代表失败）"
    return out


def predict(image_bytes: bytes, topk: int = 3) -> dict:
    return get_engine().predict(image_bytes, topk)

def gradcam(image_bytes: bytes, class_idx: int = None) -> dict:
    return get_engine().gradcam(image_bytes, class_idx)

if __name__ == "__main__":
    import sys
    r = predict(open(sys.argv[1], "rb").read())
    print(json.dumps(r, ensure_ascii=False, indent=2))
    g = gradcam(open(sys.argv[1], "rb").read())
    print("gradcam:", g["target_class"], g["latency_ms"], "ms,",
          len(g["heatmap_png_b64"]), "B b64")
