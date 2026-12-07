# KB 补充候选清单（LLM 对照审计产出）

> 来源：`evaluation/llm_judge_result.json`（44 用例，Judge 判定 3 个 WRONG）。每个候选都是 LLM 补充过、但当前知识库未覆盖的信息。
> 
> ⚠️ **候选 ≠ 事实**：入库前必须验证——对照《中国农药信息网》登记信息（作物/剂量/安全间隔期）或植保权威资料，验证通过才可进 KB（注明来源）。
> 复跑方式：`python evaluation/kb_gap_audit.py`（护栏修复后 WRONG 数下降，剩余 WRONG 的候选项即真缺口）。

## 候选总览（2 个病害有条目，共 2 项）

| 病害（模型输出空间） | 候选补充内容 | 验证状态 |
|---|---|---|
| `Tomato___Late_blight` | 氟菌·霜霉威、烯酰吗啉或霜脲·锰锌 | ⬜ 待验证 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 损失能到50%到100% | ⬜ 待验证 |

## 验证流程（入库前必走）

1. **登记核对**：中国农药信息网（www.chinapesticide.org.cn）查该药在对应作物上的登记状态、剂量、安全间隔期
2. **权威佐证**：植保站资料 / 农学教材 / 核心期刊；数字类（温度/减产率）需有文献出处
3. **入库**：验证通过的写入 `agentarts/knowledge/kb_plant_disease.jsonl` 对应条目，KB 版本号 +1，来源写进条目字段
4. **回归**：重跑 `evaluation/eval_llm_judge.py` 确认 WRONG 数下降且护栏无新增拦截

> 这套流程本身就是“进化层”叙事的证据：**知识库不是写完就不变的，它有一个可审计、可验证、持续补全的闭环**。
