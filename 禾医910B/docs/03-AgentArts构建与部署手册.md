
> 当前代码的启动方式、Runtime 输入输出和 8 个工具接口见 [接口与平台部署](../../技术文档/05-接口与平台部署.md)。下文平台配额与限制保留其原始核实日期，本次技术整理没有重新核实平台规则或新增云账号部署验收。

## ⚠️ 平台限制与实操要点（2026-10-07 情报核实，来源：华为云官方文档 + 往届情报）

以下限制直接影响本交付的接入方案，**逐条已核对官方文档**：

| # | 平台限制 | 对禾医的影响 | 对策 |
|---|---|---|---|
| 1 | **单智能体只能关联 1 个知识库**（基础版；每库 500 文档、单文件 20MB、单租户 1GB） | 禾医知识库为单库 51 条 ✓ 天然兼容；若未来分作物多库需走工作流多库方案 | 维持单库设计；JSONL 上传（51 条远低于 500 上限） |
| 2 | **stdio 型 MCP 不能直连平台**（需远程托管或函数工作流授权） | mcp_server.py 的 stdio 形态仅限本地对照；平台接入必须用 **SSE/REST 形态** | 已支持 `--sse`/`--http`；部署到公网可达主机或华为云 ECS，平台侧配远程 MCP |
| 3 | 基础版 **API 调用 500 次/天**、单智能体 30 应用、MaaS 预置 200 万 tokens | 自动化评测窗口内配额需确认 | 评测前压测调用量；必要时按需付费扩容 |
| 4 | 代码节点/函数插件/NPX 型 MCP 需**授权函数工作流** | dose_calc 等确定性工具若走函数形态需提前授权 | 全部 8 工具走标准 MCP SSE，避免函数依赖 |
| 5 | 公测流程：console.huaweicloud.com/versatile → 立即申请 → **约 5 个工作日**审核 → 基础版免费（自动续期） | 报名后立即申请，别等 | 👤 用户动作 |
| 6 | 文档对应区域华北-北京四；大赛指定区域以控制台为准 | 部署区域需与赛题要求一致 | 开通时核对 |

**往届同构赛题印证**（第十届赛题二 = ModelEngine 专业病理知识问答智能体，与禾医同构）：
一等奖作品（北师港浸大 Advocate）技术路线 = 大模型轻量化微调 + 多模态病理分析 + RAG——
与禾医"知识库溯源处方 + 多模态识别 + 识别底座微调"路线吻合，方向已获验证。
第十届自动化评测材料需提前 5 天上传（5 月 27 日 vs 材料 6 月 1 日）——
**第十一届大概率同样提前，评测窗口配额与材料截止要预留缓冲**。

## ## 0. 前置

| 事项 | 说明 |
|---|---|
| 华为云账号 + AgentArts 开通 | 报名审核通过后项目组提供代金券；自费试跑按量计费极低 |
| 大模型服务 | 平台内"托管与运行 > 模型"绑定 MaaS（DeepSeek-V3 / Qwen2.5-32B 等，有免费 token） |
| 本目录文件 | `agentarts/` 全部 + `app/`（备用演示） |

## 1. 添加模型服务（对应本地 llm_client.py）

1. 左侧导航 **「托管与运行 > 模型」** → **创建模型提供商**；
2. 提供商类型选 **MaaS**（或 OpenAI 兼容），填入 Endpoint 与 API Key；
3. 添加模型：`DeepSeek-V3`（主，处方语言组织）与 `Qwen2.5-32B`（备，问答）；
4. 连通性测试通过后保存。

> 本地对照：`app/llm_client.py` 读同样的 OpenAI 兼容三件套环境变量。

## 2. 创建知识库（对应 agentarts/knowledge/）

1. 左侧导航 **「知识库」** → 新建 `kb_heyi_plant_disease`；
2. 上传 `agentarts/knowledge/kb_plant_disease.jsonl`（51 行，一行一条）；
3. 切块参数建议（见 `knowledge/kb_usage_notes.md`）：**按行整块**（每行一类，
   约 300~500 token），不二次切分；embedding 维度用平台默认；
4. 建索引后用 3 条冒烟查询验证：
   - "番茄叶子背面有紫灰色霉层" → 应命中 `Tomato___Leaf_Mold`
   - "玉米叶上有锈褐色粉" → `Corn___Common_rust`
   - "柑橘果子红鼻子" → `Orange___Haunglongbing_(Citrus_greening)`

## 3. 接入 MCP 工具服务（对应 agentarts/mcp_server.py）

平台支持 MCP 协议工具。两种托管方式：

**方式A · 平台内直连（推荐演示）**
1. 把 `mcp_server.py` 部署到任意一台可达的 ECS/本地机（`python mcp_server.py --sse --port 9090`）；
2. AgentArts → **「工具 > MCP 服务」** → 添加 SSE 端点 `http://<host>:9090/sse`；
3. 工具清单自动发现 8 个工具（清单见 `mcp_tools_manifest.json`），逐个授权给智能体。

**方式B · 出网受限时**
- 用平台「插件」按 `mcp_tools_manifest.json` 逐个录入为 HTTP 自定义工具
  （每个工具一个 POST 端点，本仓库 `mcp_server.py --http` 模式同时暴露 REST 形态）。

> 工具一览：kb_search / get_prescription / treatment_plan / escalation_check /
> image_diagnose / record_diagnosis / dose_calc。前四个与 dose_calc 为纯知识库计算
> （零外部依赖）；image_diagnose 优先跑本地视觉底座、未加载时回退识别模型端点（见 §5）；
> record_diagnosis 追加留痕。

## 4. 构建智能体（单智能体模式）

1. **「开发 > 智能体」→ 新建（单智能体模式）**，名称 `heyi-agri-agent`；
2. **人设与提示词**：粘贴 `agent_config.json` 的 `system_prompt`
   （要点：你是植保助手禾医；事实仅来自工具与知识库；禁止新增药名与数字；
   处方输出必须带 `来源: KB:<类ID>`；高危类必须展示升级卡原文）；
3. **开场白与建议问题**：用 `agent_config.json` 的 `opening` 与 `suggested_questions`；
4. **挂载**：知识库 `kb_heyi_plant_disease` + §3 的 6 个 MCP 工具；
5. **参数**：温度 0.3（处方改写）上下浮动，最大输出 1024；
6. **文件上传**：开启图片上传（用户可拍照上传病叶，进入 image_diagnose 工具链）。

## 5. 图像识别端点（image_diagnose 的底座）

`image_diagnose` 需要一个 HTTP 端点：`POST /diagnose` (multipart file) →
`{"top": {"class_name", "name_cn", "confidence"}, "predictions": [...], "engine": ...}`。

- 权重与构建：识别模型（ResNet50，昇腾 910B 训练；PV 39 类 99.31%；跨域 27 类 69.03%）由
  队伍训练资产提供，任一台 2C4G 以上主机可跑 CPU 推理；
- **无端点时**工具自动降级：返回 `{"status":"endpoint_unavailable"}`，
  智能体提示用户改用文字描述症状（诊断流退化为问答流）——**演示永不中断**。

## 6. 编排工作流（工作流模式，对应 workflows/*.json）

1. **「开发 > 工作流」→ 新建 `workflow_diagnose`**：按 `workflows/workflow_diagnose.json`
   逐节点创建（START → 输入规整(LLM) → kb_search(MCP) → get_prescription(MCP) →
   语言组织(LLM) → 输出组装(END)）；节点间变量引用按 JSON 中 `vars` 字段；
2. 同法创建 `workflow_qa`；
3. 在单智能体的"工作流"挂载点把两条工作流挂为子能力（或按提示词路由）；
4. **测试**：平台对话窗输入 3 条冒烟（见 §2 第4步），检查来源标注与升级卡。

## 7. 运行时部署（Environment）

1. **「托管与运行 > 环境」** → 创建环境（入站网关默认，出网放行 MaaS 域名与
   MCP 服务地址，会话存储默认）；
2. 智能体 → **发布到环境**，获得对外访问 URL（可视化 Demo 入口之一）；
3. 平台自带预览对话页即为**可视化 Demo 页面**要求项的"平台形态"；
   本地形态用 `app/static/index.html`（`python main.py` 后访问 `/`）。

## 8. 验收清单（勾完即可答辩）

- [ ] 模型服务连通（平台"模型"页显示已绑定）
- [ ] 知识库冒烟 3 条命中正确
- [ ] 6 个 MCP 工具在智能体中全部可见可调
- [ ] 诊断流输出带 `来源: KB:...`
- [ ] 晚疫病/黄龙病用例出现升级卡
- [ ] 防幻觉负例（诱导禁药）输出不含知识库外药名
- [ ] 运行时 URL 可从公网访问（手机可开）
- [ ] 本地 `app/` 对照实现一键可跑（复现保底）

## 9. 常见问题

| 现象 | 处置 |
|---|---|
| MCP 服务添加后工具列表为空 | 检查出网配置(Environment)是否放行 host:port；SSE 端点须 `/sse` 路径 |
| 知识库检索不中 | 确认按"行整块"切块；查询建议开启 rerank |
| 模型输出出现知识库外药名 | 检查 system prompt 是否完整粘贴（护栏1-3缺一即失效） |
| 图片上传后无诊断 | image_diagnose 端点未部署或出网未放行；工具会返回降级提示属正常 |
