---
deployspec:
  entry_file: app/main.py
  runtime_entry: agentarts/runtime_app.py
---

# 禾医农事智能体（HeYi AgriAgent）· 华为ICT大赛第十一届创新赛 · 赛题二

> **GitHub 资料说明（2026-12-07）**：本目录同步项目源码、文档、评测证据及答辩成品；模型权重与数据集需按 [REPRODUCE.md](REPRODUCE.md) 另行准备。历史实验记录中的 `new/` 对应本目录，训练研究项目位于仓库根目录。完整入口见 [资料索引](../资料索引.md)。从仓库根目录运行本项目时，先执行 `cd 禾医910B`。

> **技术说明入口**：[技术文档](../技术文档/README.md) 按当前源码梳理架构、检索决策、融合门控、训练、接口、模型资源和验收条件。5 个小型探针参数已补入 `model/checkpoints/`；大主干模型可按带 SHA-256 的资源清单，通过 `scripts/restore_runtime_assets.py` 从现有项目恢复。下文保留原项目说明和实验语境。

> **首次运行与接口交接**：[最小环境启动](../技术文档/09-首次运行与最小环境.md)、[接口调用](../技术文档/10-接口调用与响应处理.md)、[运维排障](../技术文档/11-运维排障与交付维护.md)。`requirements-api.txt` 可独立安装 HTTP 与模板能力；`scripts/smoke_api_minimal.py` 以临时资源目录验收三个服务，无需模型和外部 Key。

> **赛题**：基于华为云 AgentArts（智果）平台的 Agent 设计和应用
> **目标**：国奖 / 世界水平。本目录是**自包含**的完整参赛交付——不依赖外部任何目录，
> 可以整体拷贝、打包、开源。
> **品牌**：禾医 HeYi —— 拍照/描述 → 诊断 → **可溯源处方** → 高危升级 → 留痕。

---

## 一、这是什么

**禾医不是一个“识病工具”，而是一个会守门、能溯源、持续进化的农事决策智能体**——
识别只是它的感官，决策才是它的价值，进化才是它的护城河。

一个面向**农作物病虫害诊断与防控决策**的智能体，按赛题二要求基于华为云 AgentArts 平台
完成**构建、编排、部署**，并提供**可视化 Demo 页面**；同时在 `app/` 提供一份**本地可运行
的对照实现**（同样的智能体逻辑跑在标准 OpenAI 兼容接口上，当前接入 AMD LLMGateway：
DeepSeek-V4-Flash 文本 + V4.1-Flash 视觉，44/44 回归实测通过），用于：
① 开发调试与回归评测；② 无华为云账号时向评委证明"逻辑真实可用，平台是托管形态"。

**三层价值主线**（识别决定下限，决策决定价值，进化决定壁垒）：

| 层 | 回答农民的问题 | 交付 |
|---|---|---|
| 识别 | “这是什么病？” | 跨域泛化 28.3%→**73.01%**（三路异质融合 v7+DINOv2+PlantNet，452 裁叶 TTA，交付路径实测 val 78.41%）；单模型 v7 为 **69.03%**，昇腾 910B 训练。**泄漏披露**：v7 训练集含 8 张 test 图，剔除后 444 子集 **68.69%**；无泄漏重训 v7c 452 为 **66.37%**（`MODEL_CARD.md` 三口径） |
| **决策** | “那我该怎么办？打什么药？” | 可溯源处方（51 条×6 字段知识库）+ 高危红色升级卡 |
| **守门** | “系统没把握时怎么办？” | 三档置信 + 定向健康门：人工复核 **2.65%** 时高危漏诊 **6.14%→3.51%**；零漏诊的真实代价是 **47.12%** 复核（val 选点，test 单次） |
| **进化** | “下次能更准吗？” | 复诊反馈闭环 → 误诊回流 → 版本迭代 |

**四层防幻觉护栏**（对外承诺，全部可验证；与 docs/02 附录「四层护栏」逐字对齐）：
1. **事实源**：处方事实只来自结构化知识库（51条×6字段：PV39全集+水稻/木薯扩展），知识库是唯一事实来源，大模型只做语言组织，每条处方输出**来源标注**（知识库条目 ID）；
2. **输入侧假药拒绝**：问题提及的药不在知识库词表 → 拒绝给用法并提示核实（假药陷阱 7/7 拦截、正常问病 0/12 误伤）；
3. **prompt 铁律**："禁止输出片段外的药名/数字/温度/百分比——**即使你认为它们在农业上是对的**"；
4. **输出侧确定性事实过滤器**：数字（带单位）+药名必须落地于给定事实，违规整段回退模板；高危病害（晚疫病/黄龙病/病毒病类）另有**强制升级卡**：隔离病株 + 联系当地植保站。

## 二、目录结构

```
禾医910B/
├── README.md                    ← 本文件
├── MODEL_CARD.md                ← 模型卡(指标/局限/昇腾910B训练溯源)
├── CHANGELOG.md                 ← 版本记录
├── docs/
│   ├── 00-赛题二规则对标总清单.md       ← 官方细则→交付物→状态 全量对照(总控)
│   ├── 01-赛题二官方要求与评分对标.md   ← 官方原文要求逐条对照（资格项先于评分）
│   ├── 02-智能体设计方案.md            ← 架构/创新点/论文对标(Chat Demeter·AgriRAG等)
│   ├── 03-AgentArts构建与部署手册.md   ← 平台操作级步骤(模型服务→知识库→MCP→工作流→运行时)
│   ├── 04-可视化Demo与演示脚本.md      ← 可视化Demo页说明 + 5分钟答辩演示脚本
│   ├── 05-社区分享帖草稿.md            ← 华为云开发者社区分享帖(赛题二入围要求)
│   ├── 06-评测报告与评分自查表.md      ← 五维度自查 + 功能回归/高危召回评测结果
│   ├── 07/08-对标学习/答辩问答          ← GitHub对标逐条对齐; 答辩问答题库
│   ├── 09-社会效益量化测算.md          ← 减药增效/成本量化框架
│   ├── 10/11/12-检测报告/性能基准/数据扩展
│   ├── 15-昇腾NPU训练与算力优化.md     ← 910B真训实录+算子/离线模型链路(资格项证据)
│   ├── 17-方法理论依据与域差实证分析.md ← 理论层:组件依据+域差实证(ρ=-0.002)+因子矩阵
│   ├── 19-创新点与获奖点提炼.md         ← 答辩用的创新点/获奖点叙事
│   ├── 20-安全策略与代价前沿.md         ← 三档置信+健康门: val选点/test单评的完整前沿与证伪记录
│   ├── eval_test_best_v3_npu.json     ← NPU重训test评测(452裁叶TTA)
│   └── train_v3_npu.log               ← 910B训练全程日志
├── agentarts/                   ← AgentArts 平台侧交付物
│   ├── runtime_app.py           ← 官方SDK运行时部署入口(AgentArtsRuntimeApp, /invocations)
│   ├── multi_agent_config.json  ← 多智能体协作编排(分诊/识别/处方/审计/升级五Agent)
│   ├── agent_config.json        ← 单智能体配置(人设/开场白/参数/工具挂载清单)
│   ├── workflows/
│   │   ├── workflow_diagnose.json  ← 诊断工作流(节点级编排定义)
│   │   └── workflow_qa.json        ← 问答工作流
│   ├── mcp_server.py            ← MCP工具服务(8工具, stdio+SSE+StreamableHTTP+REST四形态)
│   ├── mcp_tools_manifest.json  ← 工具清单(供平台插件/脚本接入对照)
│   └── knowledge/
│       ├── kb_plant_disease.jsonl  ← 知识库上传格式(51条×6字段处方)
│       ├── kb_alias_27to39.json    ← 识别27类→知识库39类 桥接映射(tests可复核)
│       ├── classes27.json          ← 识别模型输出空间清单
│       └── kb_usage_notes.md       ← 知识库切块/挂载参数建议
├── app/                         ← 本地对照实现(自包含, 不依赖华为云)
│   ├── main.py / agent_core.py / knowledge_base.py / llm_client.py
│   ├── requirements.txt
│   └── static/index.html        ← 可视化Demo页(对话+溯源面板+高危卡)
├── model/                       ← 识别底座(训练/评测/部署全链)
│   ├── checkpoints/best_v7_portable.pt ← 默认识别底座(ResNet50/27类, test 69.03%, 跨torch版本可读); 另含 best_v3(_portable)/v3_hr 权重 + health_gate_v3hr.pt + corn_gate.pt + 训练记录
│   ├── train_field_v3.py / eval_v3.py / eval_ensemble.py / eval_safety.py / policy_select.py
│   ├── export_portable.py       ← 训练机(torch2.1+昇腾) ckpt → 跨版本可读权重(逐张量指纹校验)
│   └── deploy/                  ← 端侧: best_v3_Ascend310B4.om + onnx + infer_om.py
├── results/                     ← 全部对外数字的证据 JSON；索引见 results/EVIDENCE.md
├── retrieval/                   ← 检索层(hybrid_kb四通道RRF: 名称/字段加权全文/TF-IDF余弦/BGE语义, 语义权重0.2 + risk_policy单源)
├── tests/                       ← 152 项单测(pytest: 智能体/审计/门控/视觉/桥接/schema/风险口径/复诊/第二意见/API e2e)
└── evaluation/
    ├── cases.jsonl              ← 44条评测用例(问答/诊断/高危升级/防幻觉负例)
    ├── eval_functional.py       ← 回归评测器(可对接真实LLM或模板模式)
    └── eval_protocol.md         ← 评测协议与指标定义
```

## 英文摘要 / English Abstract

**HeYi: A Traceable Agri-Agent for Crop Disease Diagnosis on Huawei Cloud AgentArts.**
HeYi turns a photo or symptom description into a traceable prescription (every
pesticide sourced from a structured 39-class knowledge base) and escalates
high-risk diseases with plant-station guidance. Four-tier anti-hallucination
guardrails (fact source / input-side fake-drug rejection / prompt iron rule /
output-side deterministic fact filter) show zero spillover on 10
induced negatives. Vision backbone: 99.31% in-distribution, **73.01%** on real-field
(three-way heterogeneous fusion; single ResNet50 v7 alone: 69.03%)
PlantDoc (27-class TTA; +3.10pp via target-domain data scaling per an
11-run controlled study) with 6.14% high-risk miss rate, reduced to **3.51% at a
2.65% manual-review budget** by a health gate whose thresholds are selected on
validation only. Leak audit: 8 test images overlapped v7's training set; the
leak-free 444-subset recheck is **68.69%** and a from-scratch clean retrain (v7c)
scores **66.37%** — all three figures are disclosed in MODEL_CARD. Retrieval:
Recall@3=1.0 / MRR=0.9833.
Eight MCP tools over stdio/SSE/REST; built, orchestrated and deployed on AgentArts.

## 二点五、识别精度：同协议对标与协议边界（定稿，2026-10-29）

> 这一节回答评委必问的一句：**"你的 73.01% 到底跟谁比？"**

### 2.5.1 同协议对照（本项目首次）

此前所有外部对标都跨越了协议。为拿到可比数字，本项目**自建**同协议基线：
`model/same_protocol_baselines.py` 用**完全相同的 official split 与评测脚本**，
只用 PlantDoc train 标签（6,720 张，不掺 PlantVillage）：

| 方法 | 训练数据 | test（TTA） |
|---|---|---|
| EfficientNet-B0（镜像权重 hash 失败→从零训，**不可比**） | 6,720 | 41.81% |
| **MobileNetV2（ImageNet）** | 6,720 | **67.48%** |
| ResNet50（ImageNet，纯 PlantDoc train） | 6,720 | 63.94%~67.26%（两次运行） |
| 禾医 v7 单模型（混合训练） | PV + pv_extra + PD train | 69.03% |
| **禾医三路融合** | 同上 + 植物基础模型特征 | **73.01%** |

> 基线为**修复 `net.eval()` bug 后**重跑的结果（见 docs/11 §17.6）。ResNet50 两次运行差 3.32pp
> （脚本未固定种子），故对外取**最高**的 MobileNetV2 67.48% 作基线——基线越高，我方增益越小，这是保守方向。

**结论：同协议下 73.01% 比最好的基线（67.48%）高 5.53pp**，
拆解为 **+1.55pp（混合训练，69.03% − 67.48%）** + **+3.98pp（三路异质融合，73.01% − 69.03%）**，两项无重叠。

> ⚠️ 这 +3.98pp **来自"融合三个异质模型"本身，与权重无关**：均匀权重 1/3 与交付的 0.3/0.4/0.3
> 在同一批 452 张上**同为 330/452 = 73.01%**（10 张预测不同、对错数相同；val 上均匀还略高 0.7859 vs 0.7841，
> `results/uniform_vs_grid.json`）。所以对外**不得表述为"权重优化贡献了几个点"**。

> **这 5.53pp 是统计显著的**（`results/baseline_significance.json`，同一批 452 张逐样本配对）：
> McNemar 精确检验不一致对子 **54 : 29，p=0.0080**，配对 bootstrap 95% CI **[+1.55, +9.51]pp**（下界 >0）。
> **但逐成员拆开并不显著**：v7 +1.55pp（p=0.51）、pn9 +3.98pp（p=0.069）、
> **dino 单路 −0.66pp（p=0.84，实际低于基线）**。
> 所以对外口径只能是"**融合系统整体**显著高于最强同协议基线"，**不能写成"每个成员都比基线强"**；
> 上面的 1.55/3.98 是点估计的贡献拆分，不是两条显著性结论。

> **我们为什么没有把口径再往上报**（2026-11-01 通宵，全部按**事先登记**的判据裁定）：
> 42 行台账逐条入档 `results/STATS_APPENDIX.md`（候选证伪 + 边界测量，每行带 verdict 与证据文件） —— 加第 4 路、替换成员、贪子选择、温度/几何平均、
> 质心/kNN 零参数成员、输入分辨率、二义复核仲裁、混合域训练与解冻主干，**没有一条同时满足
> Δtest≥1.5pp 与配对 CI 下界>0**。最有迷惑性的是"换更强的探针头"：它在 8,886 张 5 折 CV 上是
> **+2.63pp、b406/c172、p<1e-6 的真效应**，可搬回官方 452 张只剩 **+0.00~+0.44pp**
> （`cv_set_swap.json` → `swap_a_layer.json`）；再看人群拆解，CV 的 8,886 张里 95% 是 train+val，
> 同一路在 test 段就低 4.81pp（`population_gap.json`）。**结论：限制交付的是域差，不是模型容量。**
> 因此下一步是补评测集而不是再调参：把 1.5pp 变成"可确认"需要约 **1,233 张**田间难人群标注图
> （当前 452 张的功效只有 **0.307**，`power_required.json`；采集与评测口径见 `docs/21`）。

> **质量档位说明**：73.01% 对应 `HEYI_QUALITY=best`（三路融合，需额外加载 PlantNet **353MB** + DINOv2 **84MB**，
> CPU 约 5.5s/张，适合离线批量复核）。默认的 `HEYI_QUALITY=balanced` 只跑 v7+DINOv2 两路，
> 实测 test **70.80%**，CPU 中位 **259ms**/张（`results/app_latency_local.json`），适合实时交互。两者不可混用——对外引用 73.01% 时必须注明是 best 档。
>
> **该数字已用交付代码路径实测复核**（`results/deploy_verify_batch.json`）：
> v7 69.03% / DINOv2 67.26% / PlantNet 71.46% → 融合 **73.01%**，与实验口径完全一致。

### 2.5.2 与公开工作的协议差异（必须同时讲）

以 PlantDoc 数据集 DOI `10.1145/3371158.3371196` 为锚点，通过 **OpenAlex/OpenCitations
（免密钥）拉取全部 794 篇被引文献**，三级漏斗 794→111→93→18 并逐篇核实：

| 来源 | 数字 | 协议 | 可比性 |
|---|---|---|---|
| Agriculture 2026（`10.3390/agriculture16161790`） | 去重审计 PlantDoc **30.34%** | 未知（原文称 external generalization unestablished） | 量级参照 |
| Frontiers 2025（`10.3389/fpls.2025.1522985`） | ViT+MoE 纯跨域 **68%** | **无目标域标签** | 我方 +5.01pp，但我方有标签 |
| Sensors 2026（`10.3390/s26123632`） | 5-shot **54.24±0.72%** | 每类仅 5 张 | ❌ 标签量差 3 个数量级 |
| IEEE ICETCI 2026（`10.1109/icetci71772.2026.11710606`） | UDA **28.42%** | 零标签 + **限 Sub-5M 参数** | ❌ 协议与规模双不同 |
| Springer 2025（`10.1134/s1054661825700087`） | PlantDoc **96%** | **Multiclass and Multilabel**（植物种+病害层次任务） | ❌ 任务不同，不可比 |
| Frontiers 2026（`10.3389/fpls.2026.1842426`） | **92.67%** | filtered PlantDoc **随机 5 折（同域）** | ❌ 同域 vs 跨域 |

### 2.5.3 明确不宣称"世界顶级"

**在 794 篇被引文献中，未找到任何一条满足「PlantDoc train 标签 + official split +
27 类扁平分类」的外部基线。** 因此本项目：

- **不宣称"世界顶级"**；
- 只做两条可站住的表述：
  ① 比**自建同协议基线**高 **5.53pp**（同划分同脚本，可比）；
  ② 比文献中**纯跨域 SOTA**（68%）高 **5.01pp**（但对方零目标域标签，仍需标注差异）。

依据：`docs/11` §十七/§十九/§二十，机读记录 `results/benchmark_audit.json`。

## 三、60秒快速开始（本地对照实现）

```bash
cd new/app
pip install -r requirements.txt
python main.py            # 默认 http://127.0.0.1:8001
# 浏览器打开 http://127.0.0.1:8001 → 可视化Demo页
# 无大模型Key时自动进入知识库模板模式, 全部功能可用(防幻觉路径天然成立)
```

接入真实大模型（华为云 MaaS 或任意 OpenAI 兼容服务）：
```bash
export HEYI_LLM_BASE_URL=https://api.modelarts-maas.com/v1
export HEYI_LLM_API_KEY=<你的Key>
export HEYI_LLM_MODEL=DeepSeek-V3
```

## 四、与仓库外资产的关系（合规声明）

- 本目录**只读取**了既有研究结论（跨域泛化方法、39类知识库内容），以**复制内容**的方式
  内化到 `agentarts/knowledge/` 与 `app/`，**未修改、未引用任何外部路径**——
  把 `new/` 单独拷走即是一份完整可交作品。
- 训练侧证据（PlantVillage 99.31% / PlantDoc 田间 69.03%+高危漏诊率6.14%，v7 定版）属于
  "禾医识别模型"资产，赛题二交付中作为**图像诊断工具的模型底座**被引用，
  工具通过 HTTP 端点对接，端点由队伍另行托管（手册 §5 有部署说明）。

## 五、评分五维度自查（详见 docs/06）

| 维度 | 自评 | 证据位置 |
|---|---|---|
| 作品创新性 | 9/10 | 四层防幻觉护栏 + 高危升级 + 与 Chat Demeter/AgriRAG 的差异化（docs/02 §4） |
| 系统复杂性 | 8/10 | 双工作流 + 7 MCP 工具 + 知识库 + 官方SDK运行时入口 + 本地孪生（agentarts/ 全套） |
| 技术复合性 | 9/10 | AgentArts + MaaS + MCP + RAG + 视觉模型端点 + PWA式Demo（硬性要求项全绿） |
| 社会效益 | 8/10 | 高危漏诊 6.14%→3.51%（复核 2.65%）+ 零漏诊代价如实披露 47.12% + 面向小农户零门槛（docs/20、docs/06 §3） |
| 功能完备性 | 9/10 | 功能回归44/44 + 单元测试152/152 + 检索四通道MRR=0.9833 + LLM-Judge协议 + CI（evaluation/、tests/） |
