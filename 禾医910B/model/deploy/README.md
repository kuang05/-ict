# 端侧部署包（OrangePi AIpro · Ascend310B4）

## 内容
- `best_v7_Ascend310B4.om` — 禾医 v7 识别底座离线模型（47.7MB，ATC 编译自 best_v7.onnx）
- `best_v3_Ascend310B4.om` — v3 消融版本（对照用）
- `infer_om.py` — pyACL 推理最小实现

## OrangePi AIpro 部署步骤
1. 板卡刷机：CANN 8.0.RC1 固件+驱动（香橙派官网镜像）
2. 拷贝本目录与 `classes27.json`（或 v13 的 classes 清单）到板卡
3. 安装推理依赖：`pip install pillow numpy`
4. 运行：
   ```bash
   python infer_om.py --om best_v7_Ascend310B4.om --image test_leaf.jpg
   ```
5. 输出：top3 类别 + 置信度（27/30 类空间）

## 指标（云端同协议）
- PlantDoc test 452 张 TTA：top1 69.03%（v7）
- 单张推理延迟：<100ms（310B4 NPU，fp16）

## 注意
- om 与板卡固件版本需匹配（310B4 编译 → 310B4 板卡）
- 预处理与云端 eval_v3 完全一致（Resize 1.15x → CenterCrop → ImageNet 归一化）
