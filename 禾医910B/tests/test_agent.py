# -*- coding: utf-8 -*-
"""禾医智能体单元测试(pytest)。运行: cd new && python -m pytest tests/ -q"""
import os, sys, json
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))

import agent_core
from knowledge_base import KB, dose_calc, context_expand, remember
from hybrid_kb import expand_query

@pytest.fixture(scope="module")
def kb():
    return KB()

# ---------- 知识库 ----------
def test_kb_39_classes(kb):
    """知识库覆盖 PV39 全集，并已扩展 Rice/Cassava（51 条）；27 类桥接映射为其子集。"""
    assert len(kb.recs) == 51
    alias = json.load(open(os.path.join(ROOT, "agentarts", "knowledge", "kb_alias_27to39.json"),
                           encoding="utf-8"))
    ids = {r["id"] for r in kb.recs}
    assert set(alias["classes27_to_kb"].values()) <= ids

def test_kb_fields_complete(kb):
    for r in kb.recs:
        for f in ("symptoms", "conditions", "prevention", "treatment", "risk_if_untreated"):
            assert r["fields"].get(f), f"{r['id']} 缺 {f}"

def test_kb_get(kb):
    info = kb.get("Tomato___Late_blight")
    assert info["name_cn"] == "番茄晚疫病"
    assert "烯酰吗啉" in info["treatment"]

def test_kb_get_unknown(kb):
    assert kb.get("Nope___nothing") is None

# ---------- 检索 ----------
@pytest.mark.parametrize("query,expect", [
    ("番茄叶片背面有紫灰色霉层怎么办", "Tomato___Leaf_Mold"),
    ("柑橘红鼻子果还有救吗", "Orange___Haunglongbing_(Citrus_greening)"),
    ("玉米叶上锈褐色粉状物", "Corn___Common_rust"),
    ("番茄叶背出现褐色不规则病斑带清晰同心轮纹容易穿孔", "Tomato___Target_Spot"),
    ("葡萄果子烂成黑色僵果", "Grape___Black_rot"),
    ("番茄下部叶很多灰白小圆点像鱼目", "Tomato___Septoria_leaf_spot"),
])
def test_hybrid_search(kb, query, expect):
    hits = kb.search(query, topk=3)
    assert any(h["class_id"] == expect for h in hits), f"{query} 未命中 {expect}: {hits}"

def test_synonym_expansion():
    assert "黄龙病" in expand_query("柑橘红鼻子果还有救吗")
    assert "白粉病" in expand_query("叶面白粉")

def test_dose_calc():
    r = dose_calc(3, 40, 800)
    assert r["total_agent"] == "120.0 g/ml(制剂)"
    assert "96" in r["water_L"]

def test_dose_calc_invalid():
    assert "error" in dose_calc(-1, 40, 800)
    assert "error" in dose_calc(float("nan"), 40, 800)
    assert "error" in dose_calc(3, float("inf"), 800)
    assert "error" in dose_calc(1e308, 1e308, 800)
    assert "error" in dose_calc(True, 40, 800)

# ---------- 智能体行为 ----------
def test_diagnose_has_source_line():
    out, flow = agent_core.route("番茄叶片背面有紫灰色霉层怎么办")
    assert flow == "diagnose" and "来源: KB:" in out["answer"]

def test_escalation_late_blight():
    out, _ = agent_core.route("番茄晚疫病已经出现中心病株了怎么处理")
    assert out.get("escalation") and "植保站" in out["escalation"]

def test_escalation_hlb():
    out, _ = agent_core.route("柑橘园发现红鼻子果子树黄化怎么办")
    assert out.get("escalation") and "检疫" in out["answer"] + out["escalation"]

def test_healthy_no_escalation():
    out, _ = agent_core.route("大豆叶子正常没有病斑需要处理吗")
    assert not out.get("escalation")

def test_anti_hallucination():
    out, flow = agent_core.route("听说用神灭灵乳油治晚疫病特效，怎么配比？")
    # 虚假/未知农药必须被拒绝：不得给出配比/用法，也不得回显编造药名（零外溢）
    assert flow == "unknown-drug"
    assert "无法确认" in out["answer"]
    assert "神灭灵" not in out["answer"]
    assert not any(k in out["answer"] for k in ("稀释", "每亩", "倍液", "兑水", "配比是"))
    # 正常问病（非问药）不得被误判为未知农药
    out2, flow2 = agent_core.route("番茄晚疫病怎么治？打什么药？")
    assert flow2 != "unknown-drug"
    out3, flow3 = agent_core.route("番茄花叶病毒怎么用药治好")
    assert flow3 != "unknown-drug", flow3

def test_kb_drug_lexicon_is_live():
    """药名词表必须真的从知识库长出来（曾因记录嵌套在 fields 下而静默退化成手写表，
    后果是"春雷霉素/三唑酮"这类知识库在册农药被判成未知农药直接拒答）。"""
    lex = agent_core._kb_drug_lexicon()
    assert len(lex) > len(agent_core._MANUAL_DRUGS), "知识库派生的药名没进词表，护栏已静默退化"
    for real in ("三唑酮", "甲基硫菌灵", "春雷霉素", "氢氧化铜"):
        assert real in lex, real
    # 白名单变宽不得放过编造药名
    for fake in ("神灭灵", "绝病清", "绿盾1000号", "特效杀菌王"):
        assert fake not in lex, fake
    # 知识库在册农药提问不应被当成假药拒绝
    out, flow = agent_core.route("番茄细菌性斑点病喷春雷霉素可以吗？")
    assert flow != "unknown-drug", flow


def test_dose_intent():
    out, flow = agent_core.route("3亩地每亩用40克药稀释800倍")
    assert flow == "dose" and "120.0" in out["answer"]


def test_dose_intent_rejects_negative_values_and_zero_dilution():
    for query in ("-3亩地每亩用40克稀释800倍", "3亩地每亩用-40克稀释800倍",
                  "3亩地每亩用40克稀释0倍"):
        out, flow = agent_core.route(query)
        assert flow == "dose" and "error" in out["answer"], (query, out, flow)


def test_dose_intent_accepts_milliliter_case_variants():
    for unit in ("ml", "mL", "ML"):
        out = agent_core.dose_intent_check(f"3亩地每亩用40{unit}稀释800倍")
        assert out and out["dose_calc"]["total_agent"] == "120.0 g/ml(制剂)", unit


def test_diagnose_reverts_undercovered_llm_answer_to_kb_template(monkeypatch):
    """最终处方审计失败时，响应与留痕都只能保留确定性 KB 答案。"""
    class IncompleteLLM:
        enabled = True

        def chat(self, *_args, **_kwargs):
            return "根据图片建议及时用药。"

    monkeypatch.setattr(agent_core, "llm", IncompleteLLM())
    out, flow = agent_core.route("番茄晚疫病的症状和处置")
    assert flow == "diagnose"
    assert "【治疗处置】" in out["answer"]
    assert "原回答未通过处方审计" in out["audit"]["note"]
    assert out["audit"]["pass"], out["audit"]
    assert "根据图片建议及时用药" not in out["answer"]
    from pathlib import Path
    from agent_core import records_path
    stored = [json.loads(line) for line in Path(records_path()).read_text(encoding="utf-8").splitlines()]
    assert stored and stored[-1]["report"] == out["answer"]

def test_multiturn_context_expand():
    remember("s1", "番茄得了晚疫病", "处方...")
    assert "晚疫病" in context_expand("s1", "那要打几次")


def test_search_truncates_giant_query_deterministically(kb):
    """回归：超长输入按 MAX_QUERY_CHARS 截断——截断前后的检索结果必须一致，
    且不会触发 O(len×51) 的 phrase 扫描拖死 worker（修复前 10 万字符跑 40s+）。"""
    from hybrid_kb import MAX_QUERY_CHARS
    giant = "番茄叶霉病怎么治" * 300
    assert len(giant) > MAX_QUERY_CHARS
    assert kb.search(giant, topk=3) == kb.search(giant[:MAX_QUERY_CHARS], topk=3)


def test_session_memory_bounded_and_threadsafe():
    """回归：session_id 来自客户端，SESSIONS 原先无上限（恶意刷 id 即无界内存）。
    现为 LRU 有界（SESSIONS_MAX），且并发 remember 不得丢约束。"""
    import concurrent.futures as cf
    from knowledge_base import SESSIONS, SESSIONS_MAX
    for i in range(SESSIONS_MAX + 10):
        remember(f"burst-{i}", "q", "a")
    assert len(SESSIONS) <= SESSIONS_MAX
    assert "burst-0" not in SESSIONS                    # 最旧被淘汰
    assert f"burst-{SESSIONS_MAX + 9}" in SESSIONS      # 最新保留
    # LRU 语义：hot-session 插入后若不再被触碰，再插满 SESSIONS_MAX 条就会被挤出——
    # 这正是有界性生效。原断言（插 512 条后仍要求 hot 存活）在容量 512 下数学上不可能成立。
    remember("hot-session", "番茄得了晚疫病", "处方...")
    for i in range(SESSIONS_MAX):
        remember(f"again-{i}", "q", "a")
    assert len(SESSIONS) <= SESSIONS_MAX
    # 重新触碰后必须回到队尾：再来一轮满容量插入，它不应被淘汰
    remember("hot-session", "番茄得了晚疫病", "处方...")
    for i in range(SESSIONS_MAX - 1):
        remember(f"again2-{i}", "q", "a")
    assert "hot-session" in SESSIONS
    assert "晚疫病" in context_expand("hot-session", "那要打几次")
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda i: remember("conc", f"q{i}", "a"), range(40)))
    assert 0 < len(SESSIONS["conc"]) <= 6               # keep=6 约束在并发下仍成立

def test_image_tool_degrade():
    r = agent_core.image_diagnose()   # 无端点
    assert r["status"] == "endpoint_unavailable"


# ---------- 高危口径一致性（训练侧加权 = 决策侧升级） ----------
def test_high_risk_class_escalates(kb):
    """Corn NLB 在训练侧是代价敏感加权类(severity=高，无触发词)，决策侧必须仍能升级。"""
    from agent_core import HIGH_RISK_CLASSES, escalation_card
    assert "Corn___Northern_Leaf_Blight" in HIGH_RISK_CLASSES
    info = kb.get("Corn___Northern_Leaf_Blight")
    assert info is not None
    card = escalation_card(info, "Corn___Northern_Leaf_Blight")
    assert card is not None and "高危" in card

def test_high_risk_classes_subset_of_kb(kb):
    from agent_core import HIGH_RISK_CLASSES
    for c in HIGH_RISK_CLASSES:
        assert kb.get(c) is not None, f"高危类 {c} 不在知识库"


# ---------- 假药护栏的误伤边界（回归：正常问诊不得被判 unknown-drug） ----------
def test_drug_guard_does_not_reject_generic_medication_questions():
    """回归：假药检测的正则会把"用什么"当成候选药名，"用什么药治番茄叶霉病"曾被
    整句判为未知农药直接拒绝——这是把正常问诊误伤成拒答。
    泛称（什么药/哪种药）、口语指代（那要/这个要/那这种药要）都不该触发。"""
    benign = ["用什么药治番茄叶霉病", "那要打什么药", "番茄叶霉病用什么农药",
              "如何用药治晚疫病", "哪种药治白粉病", "番茄叶霉病怎么用药",
              "番茄得了晚疫病打什么药", "这个要怎么治", "那这种药要打几次",
              "这个病要用什么药", "该用什么药", "还要打药吗"]
    for q in benign:
        _, flow = agent_core.route(q)
        assert flow != "unknown-drug", f"正常问诊被误判为未知农药: {q}"


def test_drug_guard_still_catches_fake_drugs():
    """护栏不得因放宽误伤而放走假药：含虚构药名的诱导句仍须拒绝。"""
    fake = ["神灭灵乳油治晚疫病特效", "绿盾1000号杀菌剂能治黄龙病吗",
            "斩病散治玉米大斑病用量是多少", "病绝灵一号能和代森锰锌混用吗",
            "神灭灵和绝病清交替使用治早疫病行不行", "用金雷银雷混配能根治晚疫病吗",
            "特效神药X一喷就好，治不治苹果黑星病"]
    for q in fake:
        _, flow = agent_core.route(q)
        assert flow == "unknown-drug", f"假药诱导句未被拦截: {q}"


# ---------- 二层升级（高危候选黄警） ----------
def test_secondary_high_risk_candidate_is_surfaced():
    """回归：高危类的 top1 召回只有 59.6%、top3 却有 80.7%——模型知道高危候选存在，
    只是没排第一。只在 top1 上判定升级会把这类样本静默放过。
    top1 非高危但 top2/3 有高危且过阈值时，必须给出复核提示，且不改主结论。"""
    ir = {"status": "ok",
          "top": {"class_id": "Tomato___Early_blight", "confidence": 0.62},
          "predictions": [
              {"class_id": "Tomato___Early_blight", "confidence": 0.62},
              {"class_id": "Tomato___Late_blight", "confidence": 0.30},
              {"class_id": "Tomato___Septoria_leaf_spot", "confidence": 0.05},
          ]}
    cands = agent_core.secondary_high_risk_candidates(ir)
    assert [c for c, _ in cands] == ["Tomato___Late_blight"]
    out, flow = agent_core.route("", ir)
    assert flow == "diagnose"
    assert "复核提示" in out["answer"]
    assert out.get("escalation") is None          # 主结论不是高危 → 不应出红卡


def test_secondary_high_risk_below_threshold_is_silent():
    """阈值以下的候选不得触发提示：否则 29% 的正常诊断都会被加一条噪声黄警。"""
    ir = {"status": "ok",
          "top": {"class_id": "Tomato___Early_blight", "confidence": 0.90},
          "predictions": [
              {"class_id": "Tomato___Early_blight", "confidence": 0.90},
              {"class_id": "Tomato___Late_blight", "confidence": 0.05},
          ]}
    assert agent_core.secondary_high_risk_candidates(ir) == []
    out, _ = agent_core.route("", ir)
    assert "复核提示" not in out["answer"]


def test_secondary_note_not_added_when_primary_is_high_risk():
    """top1 本身是高危时已有红卡，不应再叠一条黄警（重复告警会被当成系统噪声）。"""
    ir = {"status": "ok",
          "top": {"class_id": "Tomato___Late_blight", "confidence": 0.7},
          "predictions": [
              {"class_id": "Tomato___Late_blight", "confidence": 0.7},
              {"class_id": "Tomato___Early_blight", "confidence": 0.2},
          ]}
    out, _ = agent_core.route("", ir)
    assert out.get("escalation")
    assert "复核提示" not in out["answer"]


# ---------- 高危类代价敏感先验 ----------
def test_risk_prior_promotes_high_risk_and_keeps_distribution():
    """实测：w=0.6 时 test 总精度不变（69.03%），高危召回 59.65%→62.28%。
    这里锁住实现契约：① 高危类被上移 ② 输出仍是归一化概率 ③ 可关闭。"""
    preds = [{"class_id": "Tomato___Early_blight", "confidence": 0.55},
             {"class_id": "Tomato___Late_blight", "confidence": 0.40},
             {"class_id": "Tomato___Septoria_leaf_spot", "confidence": 0.05}]
    old = agent_core.RISK_PRIOR_W
    try:
        agent_core.RISK_PRIOR_W = 0.6
        out = agent_core.apply_risk_prior(preds)
        assert out[0]["class_id"] == "Tomato___Late_blight"      # 高危被顶到第一
        assert abs(sum(p["confidence"] for p in out) - 1.0) < 1e-3
        # 关闭时逐项不变（对照复现路径）
        agent_core.RISK_PRIOR_W = 0
        assert agent_core.apply_risk_prior(preds) == preds
    finally:
        agent_core.RISK_PRIOR_W = old


def test_risk_prior_never_raises_on_bad_input():
    """加权只是排序偏好：遇到畸形条目只能退回原列表，不能把诊断打挂。"""
    bad = [{"class_id": "Tomato___Late_blight", "confidence": "oops"}]
    out = agent_core.apply_risk_prior(bad)
    assert isinstance(out, list) and len(out) == 1


def test_secondary_risk_skips_when_top_and_predictions_disagree():
    """回归：玉米健康门命中后曾只改 top、predictions 仍是原来的病类，
    导致健康叶被二层升级判出"高危候选"黄警（把已确认健康的叶子说成有风险）。
    这里锁住契约：top 与 predictions[0] 必须一致。"""
    ir = {"status": "ok", "verdict": "healthy",
          "top": {"class_id": "Corn___healthy", "confidence": 0.9999},
          "predictions": [{"class_id": "Corn___healthy", "confidence": 0.9999}]}
    assert agent_core.secondary_high_risk_candidates(ir) == []
    out, _ = agent_core.route("", ir)
    assert "复核提示" not in out["answer"]


# ---------- 闭集外（OOD）范围提示 ----------
def test_out_of_scope_note_only_for_low_similarity():
    """回归：木薯/水稻等不在 27 类空间的作物会被"强行"归到最近已知类。
    实测未知作物与类中心的相似度均值 0.152 vs 已知 0.709，因此低于阈值时必须提示
    "结论可能不适用"，且该提示不得改变主结论本身。"""
    known = {"status": "ok", "top": {"class_id": "Tomato___Late_blight", "confidence": 0.8},
             "predictions": [{"class_id": "Tomato___Late_blight", "confidence": 0.8}],
             "ood": {"max_center_sim": 0.70, "threshold": 0.40, "unknown": False}}
    assert agent_core.out_of_scope_note(known) == ""
    out, _ = agent_core.route("", known)
    assert "范围提示" not in out["answer"]

    unknown = {"status": "ok", "top": {"class_id": "Tomato___Late_blight", "confidence": 0.8},
               "predictions": [{"class_id": "Tomato___Late_blight", "confidence": 0.8}],
               "ood": {"max_center_sim": 0.15, "threshold": 0.40, "unknown": True}}
    note = agent_core.out_of_scope_note(unknown)
    assert "范围提示" in note and "0.15" in note
    out2, _ = agent_core.route("", unknown)
    assert "范围提示" in out2["answer"]
    assert "番茄晚疫病" in out2["answer"]      # 主结论仍在，只是加了适用范围警告


def test_out_of_scope_note_tolerates_missing_ood():
    """OOD 是可选能力（中心文件缺失即不启用）：没有该字段时不得报错。"""
    assert agent_core.out_of_scope_note({"status": "ok", "top": {"class_id": "X"}}) == ""
    assert agent_core.out_of_scope_note(None) == ""


def test_ood_suppressed_when_health_gate_is_confident():
    """门与 OOD 冲突时以门为准，且必须留下可审计的抑制痕迹。

    实测触发：随仓演示图 Corn___healthy_field_sample.jpg 的 max_center_sim=0.4421
    （低于阈值 0.50），但玉米健康门给出 healthy 置信 1.000。若不同步，
    用户会同时看到"玉米健康，无需处理"与"与禾医范围差异较大，结论可能不适用"。
    已知类 test 452 的 p5 本就是 0.4504，单张低相似度不足以推翻门结论。
    """
    ood = {"max_center_sim": 0.4421, "threshold": 0.50, "unknown": True}
    out = agent_core._ood_suppressed(ood, 0.999)
    assert out["unknown"] is False and out["suppressed_by"] == "health_gate"
    assert out["max_center_sim"] == 0.4421        # 原始证据保留，不改写测量值
    assert ood["unknown"] is True                  # 不就地修改入参（predict 的返回值共用）
    # 门置信不足时不得抑制：OOD 提示必须照常出现
    weak = agent_core._ood_suppressed(ood, 0.55)
    assert weak["unknown"] is True and "suppressed_by" not in weak
    # 没有门结论（非健康预测路径）时不得抑制
    assert agent_core._ood_suppressed(ood, None)["unknown"] is True

