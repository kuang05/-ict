# 知识库使用说明（AgentArts 上传）

- 文件：`kb_plant_disease.jsonl`，51 行，一行一类（含 id、中英文名、病原、严重度、
  六字段方案与 `text_block` 纯文本块）。构成：PlantVillage 39 全集 + 水稻 6 + 木薯 5 + 背景条目；
  识别模型的 27 类输出空间经 `kb_alias_27to39.json` 桥接到本库（`tests/test_kb_bridge.py` 互锁）。
- **切块参数**：按行整块（一行 = 一块，约 300~500 token），**关闭二次切分**——
  处方六字段必须留在同一块内，否则检索命中后无法整段引用来源。
- **检索参数**：top_k=2，开启 rerank（若平台提供）。
- 冒烟查询（挂载后必测）：
  1. "番茄叶子背面有紫灰色霉层" → Tomato___Leaf_Mold
  2. "玉米叶上锈褐色粉状物" → Corn___Common_rust
  3. "柑橘红鼻子果" → Orange___Haunglongbing_(Citrus_greening)
- 更新流程：修改上游 51 条处方 → 重新导出本 JSONL → 平台知识库"重新上传并重建索引"
  → 冒烟 3 条。
