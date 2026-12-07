# -*- coding: utf-8 -*-
"""风险口径单源化测试（多副本漂移防护）

对应审查项 H2/T1/T2：HIGH_RISK_CLASSES 曾在 app/agent_core.py 与 agentarts/mcp_server.py
各自复制，现统一由 retrieval/risk_policy.py 单源提供，并与别名文件互锁。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "app"), os.path.join(ROOT, "retrieval"),
          os.path.join(ROOT, "agentarts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import agent_core as ac                     # noqa: E402
import mcp_server as ms                     # noqa: E402
from risk_policy import HIGH_RISK_CLASSES, bridge_class_id  # noqa: E402


def test_risk_policy_single_source():
    """两个入口的高危清单必须与单源模块完全一致（副本漂移防护）。"""
    assert ac.HIGH_RISK_CLASSES == HIGH_RISK_CLASSES
    assert ms.HIGH_RISK_CLASSES == HIGH_RISK_CLASSES


def test_alias_high_risk_matches_policy():
    """别名文件 high_risk_in_27 必须与单源清单一致（互锁）。"""
    alias = json.load(open(os.path.join(ROOT, "agentarts", "knowledge",
                                        "kb_alias_27to39.json"), encoding="utf-8"))
    assert set(alias["high_risk_in_27"]) == set(HIGH_RISK_CLASSES)


def test_virus_escalation_extra_is_wired_in():
    """决策侧的"病毒冗余超集"必须真的参与判定，不能是死常量。

    历史缺陷：VIRUS_ESCALATION_EXTRA 注释写着"决策侧为训练侧的安全冗余超集"，
    但 is_high_risk 从未引用它，木薯三类只是靠 severity="极高" 巧合命中。
    一旦知识库 severity 字段调整，这三类病毒病就会静默失去升级卡。
    """
    from risk_policy import VIRUS_ESCALATION_EXTRA, is_high_risk

    assert VIRUS_ESCALATION_EXTRA, "超集不应为空"
    for cid in VIRUS_ESCALATION_EXTRA:
        # 即便 KB 条目缺失/severity 被改，也必须判为高危
        assert is_high_risk(cid) is True, cid
        assert ms.escalation_payload(cid)["escalation"], cid
    # 健康类绝不能被误升级
    assert is_high_risk("Corn___healthy") is False


def test_bridge_identity_and_passthrough():
    """桥接：27 类内恒等映射；未知类名原样透传（不吞）。"""
    assert bridge_class_id("Tomato___Late_blight") == "Tomato___Late_blight"
    assert bridge_class_id("Some___Unknown_Class") == "Some___Unknown_Class"


def test_mcp_treatment_plan_escalation_for_corn_nlb():
    """训练侧加权类在 MCP 决策侧必须触发升级卡（独占依赖单源清单的类）。"""
    plan = ms.treatment_plan_impl("Corn___Northern_Leaf_Blight", confidence=0.9)
    assert "error" not in plan
    assert plan["escalation"] and "高危" in plan["escalation"]


def test_mcp_escalation_check_unknown_class_passthrough():
    """未知类不得静默返回 null，必须透传 error（M4）。

    2026-10-31 调整为直接断言 escalation_payload：两形态（MCP/REST）现在共用它，
    原先靠 treatment_plan 的返回值间接推断，无法区分"两种形态结构不一致"。
    """
    out = ms.escalation_payload("Nope___nothing")
    assert out["escalation"] is None and out["error"]
    assert ms.escalation_payload("Tomato___Late_blight")["escalation"]


def test_agent_core_diagnose_bridges_model_namespace():
    """端点返回非知识库命名空间的 class_name 时，经桥接后仍应命中知识库并保持来源标注。"""
    img = {"verdict": "disease",
           "top": {"class_name": "Tomato___Late_blight", "confidence": 0.9},
           "predictions": []}
    out = ac.diagnose(user_text="", image_result=img)
    assert out["refs"] and out["refs"][0] == "Tomato___Late_blight"


def test_severity_high_prefix_escalates_consistently():
    """回归：severity 是自由文本（9 种措辞），旧实现只靠子串提示词匹配，
    漏掉裸"高"——同为 severity="高" 的 Apple___Black_rot / Rice___Leaf_Blast 不被判高危，
    而 Corn___Northern_Leaf_Blight 仅因在显式清单里才 True，口径自相矛盾。
    锁住：severity 以"高"/"极高"开头一律判高危；"中"/"中高"/"无"不得触发。"""
    from risk_policy import is_high_risk
    high = ["Apple___Black_rot", "Grape___Black_rot", "Rice___Leaf_Blast",
            "Rice___Bacterial_Leaf_Blight", "Cassava___Bacterial_Blight"]
    for c in high:
        assert is_high_risk(c, {"severity": "高", "pathogen": "真菌"}), c
    for sev in ("中", "中高", "无", "-", ""):
        assert not is_high_risk("Tomato___Early_blight", {"severity": sev}), sev
