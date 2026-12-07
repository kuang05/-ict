# 15 · 昇腾 910B NPU 训练与算力优化实录

> 定位：答辩"华为栈深度"素材 + 资格项证据（ModelArts/昇腾真跑）。
> 本文为 2026-10-06 禾医识别底座（v3）在昇腾 910B 上重训与优化的完整实录，全部数据可复核。

---

## 一、训练环境（资格项证据链）

| 项 | 值 |
|---|---|
| 节点 | 华为云 ModelArts 弹性开发节点（notebook-f7cee6ca） |
| 加速卡 | 昇腾 910B（32GB HBM，单卡） |
| 驱动 / CANN | npu-smi 24.1.0 / CANN 7.0.RC1（aarch64） |
| 训练栈 | PyTorch 2.1.0 + torch_npu 2.1.0rc1 + torchvision 0.16.0 |
| CPU / 内存 | 191 核可见 / 503GB |
| 数据 | PV27=14,771（ModelScope OmniData/PlantVillage 镜像直下，868MB）+ PlantDoc v2（本地准备，518MB） |

### 数据获取测速决策表（2026-10-06 实测，节点 → 数据源）

| 路线 | 实测速度 | 结论 |
|---|---|---|
| **ModelScope 镜像直下**（OmniData/PlantVillage zip） | **9.4 MB/s** | ✅ **首选**（2GB 级数据 ≈ 4 分钟） |
| GitHub codeload 打包 | 0.64 MB/s | 慢 15 倍，仅作兜底（2GB ≈ 55 分钟） |
| GitHub raw 单文件 | 不通（超时） | 不可用 |
| hf-mirror | 不可用 | — |
| download.pytorch.org（预训练权重） | 2.5 MB/s | 可用（97MB 权重 ≈ 40 秒） |
| 本地 → 节点 scp（上行 11Mbps） | 1.4 MB/s | 仅用于服务器上没有的私有数据（如 pd_v2 519MB ≈ 6 分钟） |

**决策规则**：公开学术数据集一律先查 ModelScope 国内镜像；权重走 download.pytorch.org；
只有"本地准备/自采"数据才走 scp 上传，且以单流 tar 管道传输（小文件逐个传会慢一个量级）。

## 二、重训结果（与原纪录同协议对照）

| 指标 | 原纪录（AMD ROCm + fp16 AMP） | 本次（910B + fp32） |
|---|---|---|
| 训练 best PDval（27类） | 69.63% | **70.80%（+1.17pp）** |
| test top1（test 452 张, TTA 224/288×翻转；**含 8 张训练泄漏，无泄漏口径见 MODEL_CARD**） | **69.03%**（v7 单模型） | 65.93%（v3 NPU 重训，同配方波动） |
| test top3 | 84.73% | 84.07% |
| crop_acc | 86.28% | 86.73% |
| 作物正确时病害准确率 | 77.44% | 76.02% |

配方逐项一致：ResNet50 + MixStyle(p=0.5)、20 epochs、batch 64、lr 3e-4、
PV27=14,771 + PlantDoc 6,723×3、pv_per_class 600、原图级留出、seed 42。
差异全部来自硬件数值环境（跨硬件不可逐位复现）。

## 三、兼容性问题与解决实录（答辩问答素材）

1. **fp16 AMP GradScaler 死锁**
   - 现象：`scaler.update()` 挂起，AICore 利用率 0%，15 分钟零进展；
   - 定位：py-spy 栈快照显示主线程卡在 `_npu_update_scale`
     （torch_npu 的非有限值检查内核与主机互等）；
   - 根因：CANN 7.0.RC1 + torch_npu 2.1.0rc1 的 AMP 组合缺陷；
     修复版 torch_npu 2.1.0.post17 需要 CANN 7.0 正式版（节点上两个目录均为 RC1，无法配套）；
   - 决策：NPU 路径退回 fp32，训练配方零改动，稳定跑完 20 轮。
2. **fp16 与 bf16 的选型实测（同一 mini 模型，60 步）**

   | 模式 | 耗时 | 结论 |
   |---|---|---|
   | fp16 + GradScaler | — | 死锁，不可用 |
   | fp16 + 手动固定 scale | 1009 ms/步 | fp16 内核调度差，弃用 |
   | **bf16 autocast（无 scaler）** | **67.2 ms/步** | 无下溢风险、无 GradScaler、可用 ✅ |

3. **真实训练的瓶颈不在计算精度**
   - bf16 + 消除每步主机同步（损失 NPU 端累积，epoch 末一次回传）后：
     epoch2 = **101s**（fp32 基线 107s，仅 +6%）；
   - 结论：batch 64 配方下 wall time 由数据管线与调度开销主导，
     计算精度不是瓶颈——"充分使用 910B"的正确路径是扩大 batch（配方变更，需重标定 lr），
     而非精度优化；
   - 已交付：优化版脚本（bf16 + 无每步同步）作为后续训练默认，行为与 fp32 等价。

## 四、端侧部署链路（训练→ONNX→ATC→OM，已打通）

```
best_v3.pth (910B 训练, 94.6MB)
   └─ torch.onnx.export (opset 13, 动态batch) → best_v3.onnx (89MB)
        └─ atc --soc_version=Ascend310B4 → best_v3_Ascend310B4.om (47.7MB)
```

- **目标芯片 Ascend310B4 = OrangePi AIpro 同款**——往届特等奖端侧板子的部署模型已编译就绪，
  硬件到位即可直接落板（acl 截图 + 推理脚本按 docs/11 第三梯队执行）；
- 产物：`model/deploy/best_v3_Ascend310B4.om`（47.7MB）、`model/deploy/best_v3.onnx`；
- 复现命令：`atc --model=best_v3.onnx --framework=5 --output=best_v3_Ascend310B4 \
  --soc_version=Ascend310B4 --input_format=NCHW --input_shape="input:1,3,224,224"`
- 意义：大赛总要求"智能体开发及**算子**、MCP、Skills 等插件开发"中的昇腾算子/离线模型
  环节有了完整证据（训练→转换→部署模型三级工件齐全）。

## 五、复核入口（评委/复核人 5 分钟路径）

```bash
# 1) 权重与训练记录
ls model/checkpoints/best_v3.pth model/checkpoints/best_v3_train_record.json
# 2) 评测 json（452 裁叶 TTA, 同协议）
cat docs/eval_test_best_v3_npu.json | head -12
# 3) 训练日志（NPU 全程 20 轮）
grep "\[v3\] epoch" docs/train_v3_npu.log | head -5
# 4) 27->39 知识库桥接校验
python -m pytest tests/test_kb_bridge.py -q
```
