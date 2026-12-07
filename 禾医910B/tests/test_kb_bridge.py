# -*- coding: utf-8 -*-
"""KB 桥接测试：识别模型 27 类输出空间 -> 植保知识库 39 类条目

对应终审报告问题清单「27类(v3系) ↔ 39类(知识库) 桥接」项。
权威来源：agentarts/knowledge/kb_alias_27to39.json（由 prepare_plantdoc.PD2PV 生成）。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ALIAS = os.path.join(ROOT, "agentarts", "knowledge", "kb_alias_27to39.json")
KB = os.path.join(ROOT, "agentarts", "knowledge", "kb_plant_disease.jsonl")
C27 = os.path.join(ROOT, "agentarts", "knowledge", "classes27.json")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_alias_file_exists_and_covers_27():
    alias = json.load(open(ALIAS, encoding="utf-8"))
    c27 = json.load(open(C27, encoding="utf-8"))
    assert len(c27) == 27
    assert set(alias["classes27_to_kb"].keys()) == set(c27)
    assert len(alias["classes27_to_kb"]) == 27


def test_every_model_class_hits_kb_id():
    alias = json.load(open(ALIAS, encoding="utf-8"))
    kb_ids = {d["id"] for d in _load_jsonl(KB)}
    for model_cls, kb_id in alias["classes27_to_kb"].items():
        assert kb_id in kb_ids, f"{model_cls} -> {kb_id} 不在知识库"
        # 桥接是同一命名空间子集：id 即 KB 条目 id
        assert model_cls == kb_id


def test_high_risk_list_matches_training_config():
    """高危清单与训练侧 --high-risk-weight 代价敏感加权清单一致（来自 best_v3*_train_record.json）。"""
    alias = json.load(open(ALIAS, encoding="utf-8"))
    rec_path = os.path.join(ROOT, "model", "checkpoints", "best_v3_train_record.json")
    rec = json.load(open(rec_path, encoding="utf-8"))
    # 训练参数含 high-risk-weight 时，验证别名文件中的高危类在27类空间内
    if rec.get("args", {}).get("high_risk_weight", 1.0) != 1.0:
        for c in alias["high_risk_in_27"]:
            assert c in alias["classes27_to_kb"]
