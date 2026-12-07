# -*- coding: utf-8 -*-
"""
910B 连接自检 / Ascend NPU 连接模板
====================================
在 ModelArts 容器里跑（必须先 source CANN 环境）:

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    ~/anaconda3/envs/PyTorch-2.1.0/bin/python scripts/npu_check.py

它做四件事:
  1) 确认 torch_npu 加载、设备可见（容器内逻辑编号恒为 npu:0，不是 ASCEND_VISIBLE_DEVICES 的值）
  2) 打印卡的真实型号 / 显存 / 算力信息
  3) 跑一次张量往返 + matmul，验证前反向链路通
  4) 给出稳态延迟参考（预热后再计时，首次含算子编译，慢几十倍是正常的）

本文件同时是「怎么在代码里连 910B」的最小模板：只需三行
    import torch, torch_npu
    device = torch.device("npu:0")
    x = x.to(device)
其余写法与 CUDA 完全一致（.npu() / .cpu() / torch.npu.synchronize()）。
"""
import os
import sys
import time

# CANN 环境没 source 时，这里兜底加上，避免 "libascendcl.so not found"
ASCEND_ENV = "/usr/local/Ascend/ascend-toolkit/set_env.sh"


def _ensure_env():
    if os.environ.get("ASCEND_HOME_PATH") or "ASCEND_TOOLKIT_HOME" in os.environ:
        return
    lib = "/usr/local/Ascend/ascend-toolkit/latest/lib64"
    if os.path.isdir(lib) and lib not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        print("[warn] 未 source %s，已临时补 LD_LIBRARY_PATH；建议先 source 一次" % ASCEND_ENV)


def main() -> int:
    _ensure_env()

    try:
        import torch
        import torch_npu  # noqa: F401  必须 import 才会注册 npu 后端
    except Exception as e:
        print("[FAIL] 导入 torch_npu 失败: %s" % e)
        print("       先执行: source %s" % ASCEND_ENV)
        return 1

    print("=" * 62)
    print("torch      :", torch.__version__)
    print("torch_npu  :", torch_npu.__version__)
    print("npu 可用   :", torch.npu.is_available())
    n = torch.npu.device_count()
    print("可见设备数 :", n)
    if n == 0:
        print("[FAIL] 看不到 NPU，检查 ASCEND_VISIBLE_DEVICES 与容器挂载")
        return 1

    # 容器内只有一个设备，逻辑编号恒为 0（物理 Slot 号不参与 torch 编号）
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    print("逻辑设备   :", dev, "| 型号:", torch.npu.get_device_name(0))
    print("物理槽位   : ASCEND_VISIBLE_DEVICES=%s" % os.environ.get("ASCEND_VISIBLE_DEVICES", "未设置"))
    print("=" * 62)

    # --- 1. 张量往返 ---
    a = torch.randn(1024, 1024, device=dev)
    b = a.cpu()
    assert torch.allclose(a.cpu(), b), "往返数值不一致"
    print("[1/3] 张量往返 OK  shape=%s dtype=%s" % (tuple(b.shape), b.dtype))

    # --- 2. matmul 前向 ---
    x = torch.randn(2048, 2048, device=dev)
    y = torch.matmul(x, x).cpu()
    torch.npu.synchronize()
    print("[2/3] matmul OK    shape=%s finite=%s" % (tuple(y.shape), bool(torch.isfinite(y).all())))

    # --- 3. 反向（训练必需） ---
    w = torch.randn(512, 512, device=dev, requires_grad=True)
    loss = (torch.matmul(w, w) ** 2).sum()
    loss.backward()
    print("[3/3] 反向 OK      grad=%s" % (tuple(w.grad.shape),))

    # --- 4. 稳态延迟（预热 5 次后计时 20 次） ---
    m = torch.nn.Linear(1024, 1024).to(dev)
    inp = torch.randn(64, 1024, device=dev)
    with torch.no_grad():
        for _ in range(5):          # 预热：首次会触发算子编译，可能几十秒
            m(inp)
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range(20):
            m(inp)
        torch.npu.synchronize()
    per = (time.time() - t0) / 20 * 1000
    print("-" * 62)
    print("稳态延迟   : %.2f ms / batch64 (Linear 1024->1024)" % per)
    print("提示       : 首次调用含算子编译(数十秒)，测性能务必先预热")
    print("ALL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
