# GitHub 对标学习与逐条对齐（学习→应用→证据）

> 复核日期：2026-09-30。方法：检索并深读 GitHub 上四类对标仓库
> （官方 SDK / AgentArts 基准 / 最近邻竞品 / 农业Agent生态），
> 把学到的模式**逐条落地到本仓库**，并给出证据文件。

---

## 一、学到了什么 → 应用在哪（模式级对标）

| # | 学习对象（GitHub） | 学到的模式 | 本仓库应用 | 证据 |
|---|---|---|---|---|
| 1 | [huaweicloud/agentarts-sdk-python](https://github.com/huaweicloud/agentarts-sdk-python)（官方SDK, ⭐16） | `AgentArtsRuntimeApp` + `@app.entrypoint` 包装智能体 → `POST /invocations`、`GET /ping`、`WS /ws`；CLI 一键部署；框架无关 | **`agentarts/runtime_app.py`**：用官方 SDK 模式包装 agent_core（SDK 缺席时自动退化为同端点的本地孪生服务）——平台部署从"手册描述"升级为"可执行代码" | runtime_app.py |
| 2 | [HScarb/agentarts-benchmark](https://github.com/HScarb/agentarts-benchmark)（AgentArts 基准） | 评测管线四段式：add→search→eval→score；BLEU/F1/LLM-Judge 分类别聚合；环境变量驱动 | **`evaluation/eval_retrieval.py`**：30 条标注检索用例，Recall@3 + MRR 指标化；结果落盘 `retrieval_eval_result.json` | retrieval_eval_result.json |
| 3 | [zhouyi041025/agri-rag-agent](https://github.com/zhouyi041025/agri-rag-agent)（荟诊，最近邻竞品） | ①混合检索 BM25+向量+RRF ②引用台账防"幽灵引用" ③农业同义词表（口语→术语）④计算外包（用药量计算工具）⑤多轮上下文⑥离线可跑 ⑦38项单测 ⑧README front-matter deployspec | **全盘吸收并部分超越**：hybrid_kb.py（IDF加权bigram+同义词表+RRF）；`dose_calc` 计算工具（第7工具）；多轮上下文（最近6轮）；tests/ 21项单测；README 增加 deployspec | retrieval/、tests/、README |
| 4 | [Kuipyy/plant-disease-agent](https://github.com/Kuipyy/plant-disease-agent) 等 | LLM编排 + 细粒度分类器 + **GradCAM 可解释性** | 可解释性列入路线图（当前以"来源标注+升级卡"作为决策可解释形态） | docs/02 §4 |
| 5 | AgroCare / PhytoNexus / Mini-PestMA（植物病害Agent生态） | 通用模式：CV模型+LLM诊断+历史记录 | 已覆盖（image_diagnose 工具 + record_diagnosis 留痕） | mcp_server.py |
| 6 | Kuipyy/plant-disease-agent（GradCAM可解释性） | 分类器+热力图解释 | **已超越**：GradCAM 热力图内置于诊断链路（vision.py，Demo页渲染） | vision.py |
| 7 | agri-rag-agent（混合检索BM25+向量） | RRF 融合 | **已对齐并超越**：四通道（名称/字段加权/TF-IDF/语义BGE）RRF，MRR 0.9833 vs 其 0.944 | retrieval/hybrid_kb.py + semantic_channel.py |

## 二、与最近邻竞品（荟诊）逐项对齐

| 能力 | 荟诊 | 禾医 | 判定 |
|---|---|---|---|
| 答案可溯源 | ✅ 句句溯源 | ✅ 来源行 + 引用面板 | 平手 |
| 混合检索 | BM25+向量+RRF | IDF加权bigram+名称/全文双通道+RRF | 平手（Recall@3 均 1.0） |
| 检索评测 | 30例 Recall@3=1.0 / MRR=0.944 | 30例 **Recall@3=1.0 / MRR=0.9833**（51 条 KB 实测；四通道 RRF，SEMANTIC_RRF_WEIGHT=0.2） | **禾医反超** |
| 单元测试 | 38项 | **152项**（含 API e2e / 门控 / 复诊 / 第二意见 / 进程级 MCP 契约） | **禾医反超** |
| 多轮对话 | 6轮 | 6轮 | 平手 |
| 计算外包 | 用药量计算 | **dose_calc（第7工具）** | 平手 |
| **高危升级** | ❌ 无 | ✅ 升级卡+漏诊率 6.14%→3.51%（复核 2.65%） | **禾医独有** |
| **识别模型底座** | ❌ 无量化 | ✅ 田间 69.03%（v7）/99.31% 同分布 | **禾医独有** |
| 在线Demo | ✅ ms.show | ❌ 待部署运行时 | 荟诊优（待办） |
| 单元测试外评测 | 检索30例 | 检索30例+功能40例+识别底座452例 | 禾医优 |

## 三、规则/得分逐条对齐（硬性规则 × 五维度 × 交付物）

### 3.1 资格与硬性规则（一票否决项）

| 规则条目 | 要求 | 对齐动作 | 证据 | 状态 |
|---|---|---|---|---|
| 华为技术门槛 | 采用赛题要求的华为技术 | AgentArts 构建/编排/部署 + MaaS + MCP（官方SDK代码级集成） | runtime_app.py、docs/03 | 🟢 代码级就绪 / 🟡 待账号实跑 |
| 赛题二-R1 构建 | AgentArts 构建智能体 | agent_config.json（人设/开场白/参数）+ 手册§4 | agentarts/ | 🟢 |
| 赛题二-R2 编排 | 工作流/工具/知识库 | 双工作流JSON + 7 MCP工具 + 51 条知识库 | workflows/、mcp_server.py、knowledge/ | 🟢 |
| 赛题二-R3 部署 | 运行时托管 | 官方SDK RuntimeApp 部署入口 + 手册§5 Environment 步骤 | runtime_app.py、docs/03 §7 | 🟢 代码级 / 🟡 待实跑 |
| 赛题二-R4 可视化Demo | Demo页面展示核心功能与交互 | 平台预览页 + 本地可视化页（溯源面板/升级卡） | app/static/index.html、docs/04 | 🟢 |
| 赛题二-R5 社区分享帖 | 入围后发布 | 成稿草稿（含标签与链接回填位） | docs/05 | 🟢 |
| 代码可复现红线 | 复核能复现答辩效果 | 本地一键运行 + 44 用例回归 + 152 项 pytest（148 通过 / 4 跳过，910B 节点实测）+ 检索评测脚本 | app/、tests/、evaluation/ | 🟢 |
| 原创 | 禁止直接搬运他赛作品 | 全部原创；引用方法在 docs/02 §3 标注 | docs/02 | 🟢 |
| 时间线 | 报名~11-30；初赛2026-12 | 未阻塞 | docs/01 §二 | 🟢 |

### 3.2 五维度逐条（最新证据版）

| 维度 | 条目 | 证据 | 状态 |
|---|---|---|---|
| 创新性 | 防幻觉四层护栏 | 10条负例零外溢（evaluation/） | 🟢 |
| 创新性 | 高危升级卡 | 8条升级用例全过（含黄龙病检疫话术） | 🟢 |
| 创新性 | 跨域泛化 28.3→**69.03** | results/eval_test_best_v7.json（test 452，TTA；随仓权重） | 🟢 |
| 系统复杂性 | 双工作流+7工具+知识库+运行时+本地孪生 | agentarts/、agentarts/runtime_app.py | 🟢 |
| 技术复合性 | AgentArts/MaaS/MCP/RAG/识别端点/OBS路线 | docs/03 各节 | 🟢 代码级 |
| 技术复合性 | 昇腾/MindSpore 实跑 | docs/07（he-yi）P0 待昇腾资源 | 🟢 已落地（2026-10-06 昇腾 910B 真训，docs/15/17） |
| 社会效益 | 高危漏诊率6.14% + 面向小农户 | model/checkpoints/best_v7_train_record.json（高危漏诊 compute_hr.py, v7=6.14%） | 🟢 |
| 社会效益 | 减药/效率量化 | 待引用农技文献补 | 🟡 |
| 功能完备性 | 44/44 回归 + 152 项 pytest（148 通过 / 4 跳过）+ Recall@3=1.0/MRR=0.9833 | evaluation/、tests/ | 🟢 |
| 功能完备性 | 演示视频成片 | 待录 | 🟡 |

## 四、本轮新增/修改文件清单

| 文件 | 动作 | 来源学习 |
|---|---|---|
| `agentarts/runtime_app.py` | 新增 | 官方SDK RuntimeApp 模式 |
| `retrieval/hybrid_kb.py` | 新增 | 荟诊混合检索+RRF；同义词表；dose_calc |
| `app/knowledge_base.py` | 重写（委托HybridKB）+ 会话记忆 | 同上 |
| `app/agent_core.py` | 剂量意图+多轮上下文接入+路由重构 | 荟诊计算外包/多轮 |
| `agentarts/mcp_server.py` | 切换HybridKB + 第7工具 dose_calc + 第8工具 safety_check | 同上 |
| `agentarts/mcp_tools_manifest.json` | 8工具 | — |
| `tests/test_agent.py` | 新增 21 断言 | 荟诊 38 单测惯例 |
| `evaluation/eval_retrieval.py` | 新增（30例 Recall@3/MRR） | agentarts-benchmark 评测管线 |
| `docs/07`（本文） | 新增 | — |

## 五、剩余差距（诚实清单，按优先级）

1. 🔴 **昇腾/MindSpore 实跑**（资格级，见 he-yi docs/07 P0）——已于 2026-10-06 解决：910B 真训 + OM 端侧模型编译；
2. 🟡 **AgentArts 账号实跑**并截图（手册 §8 验收清单 8 项）；
3. 🟡 MaaS Key 实跑 LLM 模式复测（44 用例 + LLM Judge 可学 benchmark 的 BLEU/F1/Judge 三指标）；
4. 🟡 演示视频成片 + 在线 Demo 公网地址（学荟诊的 ms.show 直连体验）；双语输出已就位（答辩英文加分项）；
5. 🟢 一手田间照片 100~300 张（doc09 指引）。
