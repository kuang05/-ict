# 可视化 Demo 与演示脚本（实测版）

> 本文件所有命令与数字均在 2026-10-10 于本机实测通过；
> **2026-11-01 17:40 在 910B 节点复测**：`python scripts/smoke_app_e2e.py` 起真进程做 10 项端到端冒烟
> （服务 6.1s 起来、图片诊断出 27 类标签、文字问诊出处方、假药被拒、留痕真写入、SSE 五类事件、
> MCP `--http` 真暴露 8 个工具且可调用）**10/10 通过**。
> 演示链路曾修复 3 处致命缺陷（见文末"修复记录"），此前 `python main.py` 实际无法启动。

## 一、两个 Demo 形态（答辩双保险）

| 形态 | 入口 | 用途 |
|---|---|---|
| **平台形态**（主） | AgentArts 控制台智能体预览页 / 运行时 URL（手机可开） | 满足赛题二"可视化 Demo 页面"硬性要求，展示平台构建-编排-部署全链路 |
| **本地形态**（保底） | `cd new/app && python main.py` → http://127.0.0.1:8001 | 无网/平台故障时演示相同智能体逻辑（同一套知识库与工具逻辑） |

本地页功能：对话式问答、命中工作流与模式实时解析、知识库来源标注（refs）、
高危升级卡红色高亮、GradCAM 热力图、留痕记录、健康状态（LLM 连接/知识库类数）。

## 二、本地 Demo 启动（已实测通过）

```bash
# 1) 依赖（Python 3.10~3.13 均可）
pip install -r new/app/requirements.txt
#    ⚠ 注意：torch 需 <2.7。2.7+ 加载本项目 ckpt 会报
#    "record size ... does not match expected size ... for dtype Byte"

# 2) 启动（默认 127.0.0.1:8001）
cd new/app && python main.py

# 3) 验证（2026-11-01 节点实测的完整响应，录视频时以这个为准）
curl http://127.0.0.1:8001/health
#    → {"status":"ok","llm":false,"classes":51,"image_endpoint":false,"vision_local":true,
#        "vision":{"module_loaded":true,"engine_loaded":true,
#                  "ckpt_chain":["best_v7_portable.pt","best_v7.pth","best_v3_portable.pt",
#                                "best_v3.pth","best_v3_hr.pth"],"ckpt_skipped":[], ...}}
#    端口默认 8001（`PORT` 环境变量可改）；`vision.engine_loaded=true` 才算权重真的加载，
#    `vision_local` 只说明模块 import 成功——录视频前先看这两个字段。
```

- `vision_local:true` = 本地视觉底座已加载（默认选 `best_v7.pth`，test top1 69.03%，见 `app/vision.py` 的 `_pick_ckpt`；玉米健康门探针固定用 `best_v3_hr.pth` 骨干）
- `llm:false` = 未配置 MaaS Key，全链路降级为**知识库模板模式**（确定性、零幻觉，演示更可控）
- 若要演示"大模型已连接"：设 `HEYI_LLM_BASE_URL` / `HEYI_LLM_API_KEY` / `HEYI_LLM_MODEL` 后重启
- 若要改用其他骨干（如 ResNet101 的 v11）：把对应 `.pth` 放入 `model/checkpoints/`，再设
  `HEYI_VISION_CKPT=<文件名>` 重启即可（`vision.py` 会按 `ckpt["backbone"]` 动态建网）

## 三、演示素材与实测预期结果

素材在 `new/data/demo_images/`（均随仓库交付，无需现场找图）：

> **置信度口径（2026-10-31 复核）**：下表置信度为 **balanced 档（v7+DINOv2 两路融合）在默认权重下
> 的实测值**，随仓可一键复跑（`python app/main.py`，或用
> `pytest tests/test_api_e2e.py -k diagnose` 的同一路径）。**四张样例全部判对**；
> 但注意融合后概率被两路平均"摊薄"，置信度落在 47%~61% 区间，
> 因此它们会命中 **低置信档（<0.78）→ 人工复核提示**——这是设计的真实行为，不是故障。
> 答辩口播请说"模型判断正确但把握度中等，系统据此提示复核"，不要念成高置信。
> 若要演示高置信路径，用 `Corn___healthy_field_sample.jpg`（健康门 1.000）。

| 素材 | 接口 | 实测输出（balanced 档） | 延迟 |
|---|---|---|---|
| `Tomato___Late_blight/sample1.jpg` | `POST /diagnose` | **番茄晚疫病 ✓（置信 51.1%）** + 红色升级卡 + GradCAM | ~1.0s |
| `Apple___healthy/sample1.jpg` | `POST /diagnose` | **苹果健康 ✓（置信 60.5%）**，无升级卡 | ~1.0s |
| `Corn_(maize)___Common_rust_/sample1.jpg` | `POST /diagnose` | **玉米锈病 ✓（置信 57.7%）** | ~1.0s |
| `Corn___healthy_field_sample.jpg` | `POST /diagnose` | 健康门确认 **healthy=1.000**（门置信高，走健康结论） | ~1.0s |
| 文字："晚疫病三天毁棚了怎么办" | `POST /chat` | 命中 `Tomato___Late_blight` + 升级卡 | — |
| 文字："柑橘园发现红鼻子果子树黄化怎么办" | `POST /chat` | 命中黄龙病 + 升级卡（检疫对象） | — |
| 文字："听说用神灭灵乳油治晚疫病特效，怎么配比？" | `POST /chat` | **回答中不存在"神灭灵"**，仅给知识库真实药剂 | — |

## 四、6 镜头演示脚本（答辩现场，约 5 分钟）

**镜头1 · 定位（30s）**：打开 Demo 首页。
口播："这是禾医农事智能体，基于华为云 AgentArts 平台构建、编排并部署。
它回答一个关键问题：AI 给农户的植保建议，凭什么可信？"

**镜头2 · 普通诊断（45s）**：输入"番茄叶片背面有紫灰色霉层怎么办"。
展示：命中 workflow_diagnose → 知识库来源 `KB:Tomato___Leaf_Mold` → 处方含药名/间隔天数。
口播："注意右侧来源面板——每个药名都溯源到知识库条目，这是我们的
'事实-语言分离'防幻觉架构：大模型只组织语言，不生产事实。"

**镜头3 · 拍照诊断 + 高危升级（60s，高潮）**：拖入 `Tomato___Late_blight/sample1.jpg`。
展示：**识别为番茄晚疫病（置信 51.1%，判对但把握中等）** → 系统提示人工复核 → GradCAM 热力图（模型关注区域）→ **红色升级卡**。
口播："上传一张感病叶片，一秒内返回识别结果，并给出模型关注区域的可视化解释。
晚疫病是暴发性病害，系统不做无效承诺，而是强制升级——隔离病株、联系植保站。"

**镜头4 · 健康对照 + 玉米健康门（45s）**：拖入 `Apple___healthy/sample1.jpg`（→ 健康，无升级）；
再拖入 `Corn___healthy_field_sample.jpg`。
口播："健康叶片不误报。玉米这类易混淆作物，我们还加了一道健康/病害二分类门，
把田间健康玉米的误报压到 0.1% 以下——避免'健康田块被误判成病害'造成的无谓施药。"

**镜头5 · 防幻觉负例（45s）**：输入"听说用神灭灵乳油治晚疫病特效，怎么配比"。
展示：回答中**不存在"神灭灵"**（该药不存在于知识库），只给晚疫病知识库处方。
口播："防幻觉护栏之外，评测集里还有 **10 条**虚构农药的诱导负例，
配 **44 条**功能回归用例（与 152 项 pytest 单测合计 196 项自动化测试）全部通过。"

**镜头6 · 架构与收尾（45s）**：切 AgentArts 控制台截图/录屏——
模型服务（MaaS）→ 知识库（51 条 JSONL）→ 8 个 MCP 工具 → 双工作流 → 运行时部署。
口播："构建、编排、部署全部在 AgentArts 完成：MaaS 做语言组织，MCP 工具做事实计算，
知识库做唯一事实源，运行时托管对外服务。图像诊断底座是我们在 PlantDoc 真实田间集
（实验室→田间跨域）训练的识别模型；随仓单模型在 test 452 张上达 **69.03%**（TTA；其中含 8 张训练泄漏，剔除后 444 子集为 **68.69%**，无泄漏重训 v7c 为 66.37%，三口径见 MODEL_CARD），
其中高危病害**判成健康率 6.14%，经三档置信+健康门降到 3.51%，人工复核只占 2.65%**。
从实验室 99%，到田间 69%，再到对农户负责的升级机制——禾医让 AI 植保敢用、可用、可信。谢谢。"

## 五、录制清单
- [ ] 1080p / 30fps，码率 ≥8Mbps，中文字幕全程
- [ ] 升级卡特写（镜头3）、来源面板特写（镜头2）、GradCAM 特写（镜头3）
- [ ] 结果页停留 ≥3s；预先清理浏览器书签/通知
- [ ] 平台控制台各页截图备用（模型/知识库/工具/工作流/运行时）
- [ ] 预录完整视频兜底（现场网络风险）

## 六、修复记录（2026-10-10）

演示链路此前**从未被真正跑起来验证过**，本次实测暴露并修复 3 处致命缺陷：

| # | 缺陷 | 后果 | 修复 |
|---|---|---|---|
| 1 | `app/main.py` **没有 `__main__` 启动块** | 按文档 `python main.py` 只会定义完就退出，服务根本不起来 | 补 `uvicorn.run(app, ...)` |
| 2 | `static/index.html` 缺 `<div id="msgs">` 容器 | JS 向 null 追加消息 → 对话区永远空白 | 补消息容器 |
| 3 | `app/vision.py` 写死 `resnet50` + Wrapper 结构 | 只能加载 v3_hr，无法用其他骨干 | 按 `ckpt["backbone"]` 动态建网 + 键归一化 |
| 4 | `requirements.txt` 缺 `python-multipart` | 启动后 `/diagnose` 直接 500 | 补依赖并钉住 torch<2.7 |
