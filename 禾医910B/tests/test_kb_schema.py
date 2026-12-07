# -*- coding: utf-8 -*-
"""知识库 schema 回归测试：防止无 fields 结构的条目再次混入（检索层 hybrid_kb 依赖）。"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KB = os.path.join(ROOT, "agentarts", "knowledge", "kb_plant_disease.jsonl")
REQUIRED_FIELDS = {"symptoms", "treatment", "prevention", "conditions", "risk_if_untreated"}


def _records():
    with open(KB, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_every_entry_has_fields():
    for d in _records():
        assert "fields" in d, f"条目 {d['id']} 缺 fields 结构"


def test_fields_complete_for_every_entry():
    for d in _records():
        missing = REQUIRED_FIELDS - set(d["fields"].keys())
        assert not missing, f"条目 {d['id']} fields 缺 {missing}"


def test_no_flat_duplicate_of_field_keys():
    """fields 子键不允许同时平铺在顶层（历史格式迁移检查）。"""
    for d in _records():
        overlap = REQUIRED_FIELDS & set(d.keys())
        assert not overlap, f"条目 {d['id']} 顶层残留平铺字段 {overlap}"


def test_ids_unique():
    ids = [d["id"] for d in _records()]
    assert len(ids) == len(set(ids)), "知识库存在重复 id"
