import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from audit import audit_answer
from knowledge_base import KB
kb = KB()

def test_clean_output_passes():
    info = kb.get("Tomato___Late_blight")
    report = (f"【诊断】{info['name_cn']}。治疗处置：{info['treatment']}。\n"
              f"来源: KB:{info['class_id']}")
    r = audit_answer(report, info["class_id"], kb)
    assert r["pass"] and r["coverage"] >= 0.6

def test_foreign_drug_flagged():
    r = audit_answer("建议使用神灭灵乳油50毫升兑水喷施。", "Tomato___Late_blight", kb)
    assert not r["pass"] and r["foreign_claims"]

def test_safety_line_whitelisted():
    r = audit_answer("治疗处置：喷药。安全提示：施药时佩戴防护用具并遵守安全间隔期，禁止超量使用。",
                     "Tomato___Late_blight", kb)
    assert r["foreign_claims"] == []

def test_unknown_class_fails_closed():
    r = audit_answer("任意", "Nope", kb)
    assert r["pass"] is False and r["coverage"] is None
    assert "没有该类别" in r["note"]


def test_empty_answer_fails_closed():
    result = audit_answer(" ", "Tomato___Late_blight", kb)
    assert result["pass"] is False and result["coverage"] is None
    assert "回答为空" in result["note"]


def test_unavailable_knowledge_base_fails_closed():
    class BrokenKB:
        def get(self, class_id):
            raise OSError("KB temporarily unavailable")

    result = audit_answer("可信处方。", "Tomato___Late_blight", BrokenKB())
    assert result["pass"] is False and result["coverage"] is None
    assert result["foreign_claims"] == []
    assert "读取失败" in result["note"]


def test_source_marker_does_not_whitelist_adjacent_unverified_dose():
    text = ("来源: KB:Tomato___Late_blight\n"
            "另外，请喷未知乳油50毫升兑水。")
    result = audit_answer(text, "Tomato___Late_blight", kb)
    assert result["pass"] is False
    assert result["foreign_claims"]


def test_safety_advisory_does_not_whitelist_extra_drug_claim():
    text = ("安全提示：施药时佩戴防护用具并遵守安全间隔期，禁止超量使用。"
            " 另外追加未知乳油50毫升。")
    result = audit_answer(text, "Tomato___Late_blight", kb)
    assert result["pass"] is False
    assert result["foreign_claims"]


def test_confidence_percentage_is_not_a_prescription_dose():
    info = kb.get("Tomato___Late_blight")
    report = (f"【诊断】{info['name_cn']}，模型置信度 85.0%。\n"
              f"【治疗处置】{info['treatment']}\n来源: KB:{info['class_id']}")
    result = audit_answer(report, info["class_id"], kb)
    assert result["pass"] and not result["foreign_claims"]
