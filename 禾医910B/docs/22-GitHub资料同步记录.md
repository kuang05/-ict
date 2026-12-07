# GitHub 资料同步记录

整理日期：2026-12-07。目标仓库：`kuang05/-ict`，分支：`main`。

## 目录与来源

仓库根目录保留训练研究项目；`禾医910B/` 收录当前参赛项目快照；`竞赛资料/` 收录比赛调研、往届分析与 2025-2026 手册。所有入口见 [资料索引](../../资料索引.md)。

同步内容包括源码、知识库、设计和部署文档、评测 JSON、研究记录、4 张演示图片及答辩 PPT/PDF。原始实验记录与比赛材料保留原有日期，本次整理没有重新训练或更新历史评测数字。

原项目中的模型权重、完整训练数据集、语义模型目录、凭据、缓存与历史压缩备份未随此次 GitHub 同步。复现资源及命令见 [REPRODUCE.md](../REPRODUCE.md)；小型训练记录 JSON 保留在 `model/checkpoints/`。

## 同步校验

- 逐文件校验复制内容的 SHA-256；仅资料导航、资源说明和跨目录引用作了编辑。
- JSON 与 JSONL 均完成解析校验。
- 新增和更新的资料入口链接均指向仓库内实际文件。
- 检查了凭据格式、私钥标记、模型权重与超限文件，未发现需要阻止上传的内容。
- `python scripts/audit_numbers.py --strict` 通过；置信度阈值表可由 `python scripts/recompute_gate_curve.py` 重算。

## 当前环境测试

在 Python 3.13.5、已安装测试依赖、未配置视觉权重和 BGE 语义模型的同步目录中运行 `python -m pytest tests/ -q`：**145 通过、7 跳过、3 未通过**。

| 用例 | 本次结果与资源条件 |
| --- | --- |
| `test_diagnose_reverts_undercovered_llm_answer_to_kb_template` | 当前输入被路由到 `qa`。同步目录缺少 `models/bge-small-zh-v1.5`；同名用例在本机带模型的原项目中单独复跑通过。 |
| `test_image_diagnose_rejects_bad_input_as_input_error` | 非法 base64 和非图片数据的断言通过；用真实演示图验证成功预测的后半段因缺少视觉权重返回 `endpoint_unavailable`。 |
| `test_image_diagnose_actually_returns_predictions` | 模块可以导入，但视觉权重未入库，预测返回 `endpoint_unavailable`。 |

其余 7 项按测试中的资源条件跳过。上述结果记录本次同步环境的实际状态；历史文档中其他测试数量和模型效果保留原有测试环境及日期。
