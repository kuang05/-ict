# 禾医 HeYi 技术仓库

面向农作物病害场景的识别与决策系统：图像或文字输入，经知识检索、病害识别、风险门控和处方审计，输出带来源的建议，并保留诊断与复诊记录。

**技术入口：[技术文档](技术文档/README.md)。** 当前可运行实现位于 `禾医910B/`；仓库根目录保留较早的训练研究代码。两套实现的实验协议和模型组合需分别引用。

## 技术链路

```mermaid
flowchart LR
    Input[图片 / 症状 / 复诊] --> API[FastAPI / AgentArts Runtime]
    API --> Core[agent_core 路由与决策]
    Core --> Vision[ResNet50 + DINOv2 + PlantNet]
    Core --> KB[混合检索与结构化知识库]
    Vision --> Gate[置信度 / 健康门 / OOD]
    Gate --> Core
    KB --> Facts[确定性处方事实]
    Facts --> Audit[事实过滤与处方审计]
    Audit --> Output[引用 / 升级卡 / 留痕]
    MCP[8 个 MCP 工具] --> Core
```

| 技术主题 | 说明 | 实现 |
| --- | --- | --- |
| 架构与代码职责 | 进程入口、调用链、当前项目与研究项目关系 | [架构与源码导航](技术文档/01-架构与源码导航.md) |
| 混合检索与可信决策 | 名称、字段加权、TF-IDF、BGE 的 RRF 融合；事实过滤与确定性回退 | [检索与可信决策](技术文档/02-检索与可信决策.md) |
| 视觉识别与安全策略 | 三个运行档位、TTA、健康门、OOD、GradCAM 与可选专家 | [视觉推理与安全门控](技术文档/03-视觉推理与安全门控.md) |
| 训练与实验 | 数据划分、混合域训练、泄漏审计、验证集选点、统计边界 | [训练数据与实验复现](技术文档/04-训练数据与实验复现.md) |
| API 与平台集成 | HTTP、SSE、Runtime、8 个工具的输入输出及启动命令 | [接口与平台部署](技术文档/05-接口与平台部署.md) |
| 运行环境与资源 | 环境变量、模型文件、SHA-256、恢复工具及故障定位 | [运行配置与模型资源](技术文档/06-运行配置与模型资源.md) |
| 验证与技术边界 | 测试、数字审计、原始证据、历史口径和待完成项 | [评测证据与验收](技术文档/07-评测证据与验收.md) |
| 研究复用 | 融合、成员选择、统计分析与部署实验的脚本分组 | [研究索引与技术边界](技术文档/08-研究索引与技术边界.md) |
| 首次交接与调用示例 | 干净环境启动、接口响应处理、记录备份及故障定位 | [首次运行](技术文档/09-首次运行与最小环境.md) / [接口调用](技术文档/10-接口调用与响应处理.md) / [运维维护](技术文档/11-运维排障与交付维护.md) |

## 本地运行

以下命令从 `禾医910B/` 目录执行，使用已选择的 Python 环境。最小 API 环境可运行文本检索和模板应答；完整视觉链路需另行安装推理依赖并补齐模型资源。Windows 与 Linux 的虚拟环境步骤见 [首次运行](技术文档/09-首次运行与最小环境.md)。

```bash
cd 禾医910B
python -m pip install -r requirements-api.txt
python scripts/smoke_api_minimal.py
python app/main.py
```

本地页面使用 `127.0.0.1:8001`，API 说明在 `/docs`，状态在 `/health`。没有 LLM 地址和 Key 时，系统采用知识库模板；没有视觉权重时，图像诊断返回降级状态。`vision_local=true` 只表示模块可导入，实际引擎状态见 `vision.engine_loaded`。

若已有原项目模型目录，可以在满足推理依赖范围的环境中先预检再恢复。工具按清单校验大小与 SHA-256，只有 `--apply` 才复制，遇到不同内容的目标文件会停止。

```bash
python -m pip install -r requirements-dev.txt -r requirements-inference.txt
python scripts/restore_runtime_assets.py --source /path/to/original/禾医910B --profile balanced
python scripts/restore_runtime_assets.py --source /path/to/original/禾医910B --profile balanced --apply
```

## 技术资产与验证

源码、工作流、工具配置、知识库、评测证据和小型探针参数已入库。大模型及完整训练数据通过资源清单与复现说明衔接。

- [自动生成的源码清单](技术文档/自动生成/源码清单.json)、[环境变量](技术文档/自动生成/环境变量清单.json)、[HTTP 路由](技术文档/自动生成/接口路由清单.json)
- [运行资源与 SHA-256](技术文档/自动生成/运行资源清单.json)、[HTTP OpenAPI](技术文档/自动生成/openapi-http.json)、[工具 REST OpenAPI](技术文档/自动生成/openapi-tools.json)
- [模型卡与泄漏披露](禾医910B/MODEL_CARD.md)、[原始证据索引](禾医910B/results/EVIDENCE.md)、[统计附录](禾医910B/results/STATS_APPENDIX.md)
- [可执行 HTTP 请求示例](禾医910B/examples/http-api.http)、[最小环境验收](技术文档/自动生成/最小环境验收结果.json)、[本轮补充整理验收](技术文档/自动生成/补充整理验收结果.json)

```bash
python scripts/technical_audit.py
python scripts/audit_numbers.py --strict
python -m pytest tests/ -q
```

技术文档记录实际代码与验证条件。历史材料中的 73.01% 属于三路融合、规定的 PlantDoc 划分和 TTA 协议；v7 的训练泄漏、444 子集复核和无泄漏重训结果必须同时披露，不能将该数字解释成任意运行档位的田间准确率。

2026-12-07 恢复 balanced 模型资源后的本机验证：**170 项测试通过、44/44 功能回归通过、10/10 独立服务冒烟通过**；30 条检索用例 Recall@3=1.0、MRR=0.9833。实际环境和原始命令见 [技术验收结果](技术文档/自动生成/技术验收结果.json)。

同日补充：带 balanced 模型的完整回归为 **173 项全部通过、无跳过**；干净的 Python 3.13 API 环境中，三个服务进程的 **36/36 项检查通过**。最小验收无模型、无外部 Key，覆盖 8 个 REST 工具、图片降级、SSE、记录与导出；23 条 HTTP 示例经请求结构核对。GitHub 技术 CI 增加 Ubuntu、Windows 最小环境检查。

较早训练项目的说明见 [TRAINING_README.md](TRAINING_README.md)，原研究文档见 [docs/README.md](docs/README.md)。竞赛和答辩材料仍可从 [资料索引](资料索引.md) 查阅。
