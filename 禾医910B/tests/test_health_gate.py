# -*- coding: utf-8 -*-
"""通用健康门 + 三档置信度策略的用例。

运行: cd new && python -m pytest tests/test_health_gate.py -q
分两层：纯逻辑用例（策略表/文案分支）不依赖权重，任何机器都要过；
需要真权重/真图的用例在资产缺失时 skip（模型与演示图 gitignored）。
"""
import concurrent.futures as cf
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))

import agent_core

_CK = os.path.join(ROOT, "model", "checkpoints")
_HEALTH_GATE_CK = os.path.join(_CK, "health_gate_v3hr.pt")
_DEMO = os.path.join(ROOT, "data", "demo_images")
_need_weights = pytest.mark.skipif(
    not (os.path.exists(_HEALTH_GATE_CK) and os.path.exists(os.path.join(_CK, "best_v3_hr.pth"))
         and os.path.isdir(_DEMO)),
    reason="健康门权重/演示图未随仓(gitignored)")


def _ir(**kw):
    """拼一个 image_diagnose 形状的返回值，只填被测分支关心的字段。"""
    base = {"status": "ok", "engine": "resnet50_cpu", "latency_ms": 12,
            "confidence": 0.83, "confidence_tier": "high", "verdict": "disease",
            "health_gate": None, "unclear_reason": None,
            "top": {"class_id": "Tomato___Late_blight", "confidence": 0.83, "name_cn": "番茄晚疫病"},
            "predictions": []}
    base.update(kw)
    return base


# --------------------------------------------------------------------- VLM 触发策略
def test_vlm_not_triggered_on_high_conf_disease():
    """高置信病害不触发——线上 60% 图片低于 0.78，无差别触发等于每图一次 VLM。"""
    need, reason = agent_core.vlm_review_needed(_ir())
    assert (need, reason) == (False, None)


def test_vlm_triggered_on_low_conf_high_risk():
    ir = _ir(confidence=0.41, confidence_tier="low",
             top={"class_id": "Potato___Late_blight", "confidence": 0.41, "name_cn": "马铃薯晚疫病"})
    assert agent_core.vlm_review_needed(ir) == (True, "low_conf_high_risk")


def test_vlm_not_triggered_on_low_conf_ordinary_class():
    """低置信但非高危：不值得花钱复核（错判代价低），否则触发率失控。"""
    ir = _ir(confidence=0.41, confidence_tier="low",
             top={"class_id": "Apple___scab", "confidence": 0.41, "name_cn": "苹果黑星病"})
    assert agent_core.vlm_review_needed(ir) == (False, None)


def test_vlm_triggered_on_health_gate_flag():
    ir = _ir(verdict="unclear", unclear_reason="health_gate_flag",
             health_gate={"p_disease": 0.93, "flagged": True, "threshold": 0.81})
    assert agent_core.vlm_review_needed(ir) == (True, "health_gate_flag")


def test_vlm_needed_tolerates_degraded_result():
    assert agent_core.vlm_review_needed(None) == (False, None)
    assert agent_core.vlm_review_needed({"status": "endpoint_unavailable"}) == (False, None)


# --------------------------------------------------------------------- 档位常量
def test_thresholds_are_the_measured_ones():
    """0.78/0.15/0.81 是 pd_v3 实测选点(证据 new/results/policy_v7_online.json)，改动须同步文档。"""
    assert agent_core.CONF_GATE == 0.78
    assert agent_core.CONF_REVIEW == 0.15
    assert agent_core.HEALTH_GATE_T == 0.81
    assert agent_core.CONF_REVIEW < agent_core.CONF_GATE


# --------------------------------------------------------------------- 文案分支
def test_healthy_conclusion_drops_spray_warning():
    """判定"无需处理"却附"施药时佩戴防护用具"是自相矛盾的话术（曾实测输出）。"""
    info = dict(agent_core.get_prescription("Tomato___healthy"))
    txt = agent_core.template_report(info, 0.93)
    assert "无需施药" in txt
    assert "施药时佩戴防护用具" not in txt


def test_disease_conclusion_keeps_spray_warning():
    info = dict(agent_core.get_prescription("Tomato___Late_blight"))
    txt = agent_core.template_report(info, 0.9)
    assert "施药时佩戴防护用具并遵守安全间隔期" in txt


def test_health_gate_flag_does_not_say_no_action_needed():
    """门报警时必须转人工，不能回一段"无需处理"的健叶结论——那正是漏诊本身。"""
    ir = _ir(verdict="unclear", unclear_reason="health_gate_flag", confidence=0.9,
             top={"class_id": "Tomato___healthy", "confidence": 0.9, "name_cn": "番茄健康"},
             health_gate={"p_disease": 0.93, "flagged": True, "threshold": 0.81})
    res = agent_core.diagnose("", ir)
    assert "健康门" in res["answer"] and "植保站" in res["answer"]
    assert "无需处理" not in res["answer"]


def test_low_confidence_unclear_wording_unchanged():
    res = agent_core.diagnose("", _ir(verdict="unclear", unclear_reason="low_confidence",
                                      confidence=0.07))
    assert "未检出明确病斑特征" in res["answer"]


# --------------------------------------------------------------------- 真权重用例
@_need_weights
def test_health_gate_contract_and_val_selected_threshold():
    import vision
    img = open(os.path.join(_DEMO, "Corn___healthy_field_sample.jpg"), "rb").read()
    g = vision.health_gate(img)
    for k in ("available", "p_disease", "threshold", "flagged", "confidence", "selected_on"):
        assert k in g, k
    assert 0.0 <= g["p_disease"] <= 1.0
    assert g["flagged"] == (g["p_disease"] >= g["threshold"])
    # 阈值必须来自权重里固化的 val 选点，而不是运行时拍脑袋
    assert g["threshold"] == 0.81 and g["selected_on"] == "val(1714)"


@_need_weights
def test_health_gate_is_deterministic_and_thread_safe():
    """门是每图必过路径；骨干/权重单例改为锁内构建后，并发结果必须与串行逐位一致。"""
    import vision
    img = open(os.path.join(_DEMO, "Corn___healthy_field_sample.jpg"), "rb").read()
    serial = [vision.health_gate(img)["p_disease"] for _ in range(3)]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        par = list(ex.map(lambda _: vision.health_gate(img)["p_disease"], range(8)))
    assert len(set(serial)) == 1 and len(set(par)) == 1
    assert serial[0] == par[0]


@_need_weights
def test_corn_gate_still_reports_winning_class_confidence():
    """重构 corn_gate 时保持返回口径不变（confidence = 胜出类概率），否则历史用例/文档全对不上。"""
    import vision
    img = open(os.path.join(_DEMO, "Corn___healthy_field_sample.jpg"), "rb").read()
    g = vision.corn_gate(img)
    assert g["healthy"] is True and 0.5 <= g["confidence"] <= 1.0


@_need_weights
def test_diagnose_attaches_gate_evidence_for_healthy_predictions():
    img = open(os.path.join(_DEMO, "Corn___healthy_field_sample.jpg"), "rb").read()
    r = agent_core.image_diagnose(image_bytes=img)
    assert r["status"] == "ok"
    assert r["verdict"] in ("healthy", "unclear")
    if r["verdict"] == "unclear":
        assert r["unclear_reason"] in ("health_gate_flag", "low_confidence")
