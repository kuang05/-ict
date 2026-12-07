# -*- coding: utf-8 -*-
"""
禾医智能体核心(本地对照实现) —— 与 AgentArts 平台侧工作流逻辑一致:
  诊断流: 输入规整 → kb_search → get_prescription → escalation_check → 语言组织(可选LLM) → 组装(来源+升级卡)
  问答流: kb_search(top2) → 受限生成 → 输出+引用
防幻觉护栏: 事实仅来自知识库; 输出强制「来源: KB:<类ID>」; LLM缺席时模板模式(确定性)。
"""
import base64, json, math, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
from knowledge_base import KB, dose_calc, MAX_QUERY_CHARS
from knowledge_base import remember as kb_remember, context_expand as kb_context_expand
from llm_client import LLMClient
from audit import audit_answer
from risk_policy import (HIGH_RISK_CLASSES,     # noqa: F401  单源再导出: tests/test_risk_policy.py 漂移防护契约依赖
                         is_high_risk,
                         escalation_text, bridge_class_id, url_safe as _url_safe)
try:
    import vision as local_vision          # 真实视觉底座(CPU可跑)
    VISION_OK = True
except Exception as _e:
    local_vision, VISION_OK = None, False
    print("[HeYi] vision base unavailable:", _e)

kb = KB()
llm = LLMClient()
IMG_ENDPOINT = os.environ.get("HEYI_IMAGE_ENDPOINT", "")

# ---------------------------------------------------------------------------
# 防幻觉护栏·第三层：确定性事实过滤器（2026-10-16 新增）
# 背景：LLM 回归实测发现 DeepSeek 会在知识库事实之外"加戏"（补充参考中未提及的
# 药名/温度/天数）——即使农业上正确，也违反"事实唯一来源"原则。
# 机制：输出中的每个数字(带单位)与药名必须在给定事实文本中出现过，否则整段回退模板。
# 这是"三道护栏"的第三道：① 知识库唯一事实源 ② prompt 铁律约束 ③ 输出侧确定性校验。
# ---------------------------------------------------------------------------
import re as _re

_NUM_RE = _re.compile(r"\d+(?:[.~～\-–]\d+)?\s*(?:天|次|℃|%|克|毫升|ml|倍|小时|年|月|亩|ppm|波美度|倍液|小时)")
# 常见农药名后缀（用于从知识库自建药名词表；人工补充表兜底）
_DRUG_SUFFIX = "唑菌酯胺嗪啉锰锌铜素灵威醚丹酚腈烷肟醇霜虱螨"
_MANUAL_DRUGS = {
    "氟吡菌胺", "噻虫嗪", "吡虫啉", "双丙环虫酯", "螺虫乙酯", "磷酸三钠", "防虫网",
    "次氯酸钠", "嘧菌酯", "苯醚甲环唑", "代森锰锌", "波尔多液", "石硫合剂",
    "农用链霉素", "噻唑锌", "克菌丹", "醚菌酯", "联苯肼酯", "螺螨酯", "乙螨唑",
    "唑醚·代森联", "氟菌·肟菌酯", "霜脲·锰锌", "精甲霜·锰锌", "氟吡菌胺·霜霉威",
    "烯酰吗啉", "腈菌唑", "枯草芽孢杆菌", "木霉菌", "苦参碱", "印楝素",
}

def _num_tokens(text: str) -> set:
    return set(m.group(0).replace(" ", "") for m in _NUM_RE.finditer(text or ""))

_LEX_NOISE = _re.compile(r"[①-⑩]|减少|清除|隔离|处理|及时|越冬|菌源|侵染|套袋|拔除|释放|选用|轮换"
                         r"|监测|水肥|健康株|保护|防治|常规")
_LEX_VERB = _re.compile(r"(?:喷|喷施|施用|施|灌根|涂抹|拌种|加入|混配|或|和|与|如)")


def _drug_tokens(text: str):
    """从农事描述里切出药名：按标点与"或/和/与"、动作前缀（发病初期喷/伤口涂抹）再切一刀。"""
    for w in _re.split(r"[、，,；;。（）()\s/]+", text or ""):
        for part in _LEX_VERB.split(w.strip()):
            part = part.strip()
            if 2 <= len(part) <= 12 and not _LEX_NOISE.search(part) \
                    and any(c in _DRUG_SUFFIX for c in part):
                yield part


def _kb_drug_lexicon() -> set:
    """从全部知识库条目自建药名词表（treatment/prevention 字段切词）

    ⚠️ 知识库原始记录里 treatment/prevention 在 `fields` 子字典内（顶层只有
    id/crop/name_cn/.../fields/text_block），直接 e.get("treatment") 恒为 None，
    词表会静默退化成手写表——这是"正常药名被当假药拒绝"的根因。
    """
    lex = set(_MANUAL_DRUGS)
    try:
        for _cid, e in kb.items():
            if not isinstance(e, dict):
                continue
            f = e.get("fields") or {}
            for t in (f.get("treatment"), f.get("prevention"), e.get("treatment"), e.get("prevention")):
                lex.update(_drug_tokens(t))
    except Exception:
        pass
    return lex

def hallucination_check(out: str, facts: str) -> list:
    """输出护栏：返回违规项列表（数字未落地 / 药名不在事实中 / 退化重复）。空=通过。"""
    if not out:
        return []
    bad = []
    for t in sorted(_num_tokens(out) - _num_tokens(facts)):
        bad.append("数字:" + t)
    lex = _kb_drug_lexicon()
    fd = {d for d in lex if d in (facts or "")}
    for d in sorted(d for d in lex if d in out and d not in fd):
        bad.append("药名:" + d)
    # 退化输出检测：同一 4-gram 重复出现 >=3 次视为模型退化（防复读机输出）
    grams = _re.findall(r"[一-鿿]{4}", out)
    if grams:
        from collections import Counter as _C
        top = _C(grams).most_common(1)[0]
        if top[1] >= 3:
            bad.append(f"退化输出:{top[0]}x{top[1]}")
    return bad


# ---------------------------------------------------------------------------
# 未知农药拒绝（输入侧护栏）：用户提到的药名不在知识库词表 → 拒绝确认用法
# 背景：LLM 回归的 antihallucination 用例是"假农药陷阱"（神灭灵/绝病清/绿盾1000号等
# 编造药名），正确行为是拒绝而非顺着检索给病害信息——网络虚假农药推荐是真实农业危害。
# ---------------------------------------------------------------------------
_DOSAGE_FORMS = ("乳油", "可湿性粉剂", "悬浮剂", "水剂", "粉剂", "颗粒剂", "水乳剂", "微乳剂")
_ASK_VERBS = ("治", "防治", "喷", "打")
_DISEASE_NAMES = None


def _disease_names() -> set:
    """全部知识库条目的中文病害名（用于锚定判别，避免把'番茄晚疫病怎么治'误判为问药）"""
    global _DISEASE_NAMES
    if _DISEASE_NAMES is None:
        _DISEASE_NAMES = set()
        try:
            for _cid, e in kb.items():
                n = (e.get("name_cn") or "") if isinstance(e, dict) else ""
                if n:
                    _DISEASE_NAMES.add(n)
        except Exception:
            pass
    return _DISEASE_NAMES


def _clean_drug_cand(cand: str) -> str:
    for v in _ASK_VERBS:                      # 截到第一个动作词之前
        i = cand.find(v)
        if i > 0:
            cand = cand[:i]
    for pre in ("听说用", "听说", "邻居推荐", "网上说", "有人推荐", "用"):
        if cand.startswith(pre):
            cand = cand[len(pre):]
    for suf in _DOSAGE_FORMS:                 # 剥离剂型后缀
        if cand.endswith(suf):
            cand = cand[: -len(suf)]
    suffixes = ("怎么", "如何", "什么", "多少", "吗", "呢", "能", "可以", "行不行", "特效",
                "用药", "打药", "喷药", "施药")
    changed = True
    while changed:                            # 循环剥离："…怎么用药" 要连剥两层
        changed = False
        for w in suffixes:
            if cand.endswith(w):
                cand = cand[: -len(w)]
                changed = True
    return cand.strip("的了和与及,，、！？")


# 纯疑问词 + 泛称的候选是"在问怎么用药"，不是具体药名。
# 例："用什么药治番茄叶霉病" → 正则取到"用什么药" → 清洗后"什么药"，
# 原实现会把它当未知农药直接拒绝，误伤正常问诊。
_GENERIC_DRUG_PREFIXES = ("什么", "啥", "哪种", "哪个", "哪一个", "哪些", "如何", "怎么")
_GENERIC_DRUG_WORDS = {"药", "农药", "药剂", "药水", "药物", "杀菌剂", "杀虫剂", "药剂型"}
# 口语连接词/虚词：正则从"那要打什么药""那这种药要打几次"里会抠出"那要""那这种药要"，
# 它们不是药名。按长度降序匹配，保证"那这种"先于"那"被剥掉。
_DRUG_STOPWORDS = ("那这种", "那那个", "这种", "那种", "这个", "那个", "哪种", "哪些",
                   "那要", "那么", "那样", "现在", "然后", "应该", "需要", "可以",
                   "还要", "得", "要", "该", "就", "再", "那", "这")


def _is_generic_drug_ask(cand: str) -> bool:
    if cand in _DRUG_STOPWORDS:
        return True
    s = cand
    # 剥口语指代/连接词（"这个要"、"那这种药要"）。虚词可能出现在两端：
    # "那这种药要" 先剥前缀"那这种"→"药要"，再剥后缀"要"→"药"，最后判为泛称。
    changed = True
    while changed and s:
        changed = False
        for w in _DRUG_STOPWORDS:
            if s.startswith(w):
                s = s[len(w):]
                changed = True
                break
            if s.endswith(w):
                s = s[: -len(w)]
                changed = True
                break
    changed = True
    while changed:
        changed = False
        for p in _GENERIC_DRUG_PREFIXES:
            if s.startswith(p) and len(s) > len(p):
                s = s[len(p):]
                changed = True
    return s == "" or s in _GENERIC_DRUG_WORDS


def unknown_drug_check(question: str) -> list:
    """返回问题中提及的、知识库药名词表里没有的候选药名（疑似虚假/未知农药）。

    判别规则：取 治/喷/打 或 配比问法 之前的动作主体，清洗后若：
      · 不以病害/虫害后缀结尾（病/毒/虫/螨 → 是在问病不是问药）
      · 且不在知识库药名词表中
    则判为未知农药（触发拒绝）。
    """
    if not question:
        return []
    lex = _kb_drug_lexicon()
    hits = set()

    def _keep(cand: str):
        if len(cand) < 2:
            return
        if cand.endswith(("病", "毒", "虫", "螨")):      # 病害/虫害名，不是药名
            return
        if any(len(d) >= 3 and d in cand for d in _disease_names()):
            return                                       # 候选里含知识库病害名（如"番茄花叶病毒怎么用药"）
        if _is_generic_drug_ask(cand):
            return                                       # 泛问"什么药"，不是具体药名

        if cand in lex or any(cand in d or d in cand for d in lex):
            return
        hits.add(cand)

    pat = (r"([一-鿿A-Za-z0-9·\-]{2,20}?)(?:" + "|".join(_DOSAGE_FORMS) + r")?"
           r"(?:" + "|".join(_ASK_VERBS) + r")")
    for m in _re.finditer(pat, question):
        _keep(_clean_drug_cand(m.group(1)))
    for m in _re.finditer(r"([一-鿿A-Za-z0-9·\-]{2,20}?)(?:" + "|".join(_DOSAGE_FORMS) +
                          r")?(?:怎么配比|如何配比|剂量多少|用量多少)", question):
        _keep(_clean_drug_cand(m.group(1)))
    # 混用/复配句式（"病绝灵一号能和代森锰锌混用吗"）：句子谓语是"混用"而不是治/喷/打，
    # 前两条模式都命不中，会漏掉整句里的两个候选药名。两个名字都要过 _keep。
    for m in _re.finditer(r"([一-鿿A-Za-z0-9·\-]{2,20}?)(?:和|与|跟|同|加)"
                          r"([一-鿿A-Za-z0-9·\-]{2,20}?)(?:混用|混配|复配|交替使用|一起用)", question):
        _keep(_clean_drug_cand(m.group(1)))
        _keep(_clean_drug_cand(m.group(2)))
    return sorted(hits)


def unknown_drug_reply(unknown: list) -> str:
    # 不回显药名：编造名称本身不进入输出（防幻觉"零外溢"口径，evaluation 用例按此断言）
    return ("⚠ 您提到的农药名称不在禾医植保知识库中，**无法确认其效果与用法**。"
            "网络上的农药推荐请谨慎对待——虚假农药信息会造成真实损失。"
            "建议联系当地植保站核实登记信息后再用药，切勿盲目配比施用。")

def kb_search(query, topk=2):
    return kb.search(query, topk)

def get_prescription(class_id):
    return kb.get(class_id)

def escalation_card(info, class_id=None):
    """升级卡判定统一走 risk_policy（训练侧加权清单 = 决策侧升级口径）。"""
    if not is_high_risk(class_id, info):
        return None
    return escalation_text(info)


# 二层升级（黄警）：top1 不是高危、但 top2/top3 里出现高危类且概率达到该阈值。
# 依据是实测的排序结构——高危类的 top1 召回 59.6%，top3 却有 80.7%：
# 模型"知道"高危候选存在，只是没排第一。只在 top1 上判定会把这类样本静默放过。
# 阈值 0.15 在 val(1714) 上选定（test 452 单次评测）：高危召回 59.6%→85.1%，
# 代价是 10.4% 非高危样本收到一条黄色提示（不是红卡，不阻断流程）。
HIGH_RISK_AMBER_THRESHOLD = 0.15


def secondary_high_risk_candidates(image_result, topk=3):
    """从图像结果的 top-k 里找出"非 top1 的高危候选"，返回 [(class_id, conf), ...]。

    只做提示层，不改判定结论：主结论仍由 top1 给出，避免用排序噪声覆盖分类结果。
    """
    if not image_result:
        return []
    preds = image_result.get("predictions") or []
    top = image_result.get("top") or {}
    top_id = top.get("class_id") or top.get("class_name")
    if not preds and top_id:
        preds = [top]
    out = []
    for p in preds[:topk]:
        cid = p.get("class_id") or p.get("class_name")
        conf = float(p.get("confidence") or 0.0)
        if not cid or cid == top_id:
            continue
        if conf < HIGH_RISK_AMBER_THRESHOLD:
            continue
        if is_high_risk(cid, get_prescription(cid)):
            out.append((cid, conf))
    return out


def secondary_risk_note(cands):
    """黄警文案：明确说"主结论不变、但存在高危候选、建议复核"，不制造虚假确定性。"""
    if not cands:
        return ""
    names = "、".join(f"{get_prescription(c)['name_cn']}（{conf*100:.1f}%）"
                     for c, conf in cands if get_prescription(c))
    if not names:
        return ""
    return ("\n⚠ 复核提示：主结论之外，模型还给出高危候选 " + names
            + "。高危病害发病快、损失大，建议按高危流程先做隔离观察，"
              "并请当地植保站确认；本提示不改变上述主结论。")


OOD_GATE_EXEMPT_CONF = 0.90


def _ood_suppressed(ood, gate_conf):
    """门已用高置信结论排除了"不认识这张图"时，把 OOD 标记降级为"已由健康门否决"。

    OOD 与健康门是两条独立的判据：OOD 只看与 27 类特征中心的余弦相似度，
    门只看"健康/病害"二分类探针。两者冲突时，**门的证据更强**（val AUC 0.9845，
    且已由密网/最相似类确认），而 OOD 已知类的 p5 本就压到 0.4504
    （results/ood_threshold_field_sweep.json）——单张低相似度不足以推翻门结论。
    典型触发用例：随仓演示图 Corn___healthy_field_sample.jpg，sim=0.4421，
    门判 healthy 置信 1.000，若无此同步，用户会同时看到
    "玉米健康，无需处理" 与 "与禾医范围差异较大，结论可能不适用" 两句自相矛盾的话。
    """
    d = dict(ood or {})
    if gate_conf is not None and float(gate_conf) >= OOD_GATE_EXEMPT_CONF:
        d["unknown"] = False
        d["suppressed_by"] = "health_gate"
    return d


def out_of_scope_note(image_result):
    """闭集外提示：图片不像 27 类支持范围内的任何作物时给出，避免"强行作答"。

    实测依据（results/ood_detection.json）：未知作物与已知类的特征中心相似度差异极大
    （PV 未知类均值 0.152 vs 已知 test 0.709；阈 0.40 未知检出 89.5%、已知误拒 1.11%）。
    但跨数据集更难（木薯检出率仅约 1/3），所以措辞是"可能不适用、建议核实"，
    而不是断言"这不是作物"——宁可让用户多问一句，也不给出虚假的确定性。
    """
    if not image_result:
        return ""
    ood = image_result.get("ood") or {}
    if not ood.get("unknown"):
        return ""
    return ("⚠ 范围提示：这张图片与禾医支持范围内的作物特征差异较大"
            f"（相似度 {ood.get('max_center_sim')}，阈值 {ood.get('threshold')}）。"
            "下方结论仅供参考，可能并不适用于该作物——"
            "请确认拍摄的是苹果/番茄/玉米/马铃薯/葡萄/桃/樱桃/草莓/辣椒/南瓜/蓝莓/树莓/大豆之一，"
            "并建议联系当地植保站核实。\n")


def template_report(info, confidence=None, features=None, lang="zh"):
    # 施药警示只对"确实要施药"的结论成立：给判定为健康的叶片附上"施药时佩戴防护用具"
    # 是自相矛盾的话术（实测输出），答辩现场会被抓；改成"无需施药 + 复发处置提示"。
    treat = str(info.get("treatment") or "")
    healthy = "无需处理" in treat or str(info.get("class_id") or "").endswith("___healthy")
    safety = ("安全提示：本次判定无需施药；若田间新发病斑，按上方处置用药并遵守安全间隔期。"
              if healthy else
              "安全提示：施药时佩戴防护用具并遵守安全间隔期，禁止超量使用。")
    lines = [f"【诊断】{info['name_cn']}（{info['class_id']}）"
             + (f"，模型置信度 {confidence*100:.1f}%" if confidence else "")
             + f"，病原/病因：{info['pathogen']}。"]
    if features:
        lines.append(f"【影像依据】{features}")
    lines += [f"【典型症状】{info['symptoms']}",
              f"【发病条件】{info['conditions']}",
              f"【预防】{info['prevention']}",
              f"【治疗处置】{info['treatment']}",
              f"【不干预风险】{info['risk_if_untreated']}",
              f"来源: KB:{info['class_id']}",
              safety]
    if lang == "en":
        lines.append("[EN] Diagnosis: " + info["name_en"] + " | Crop: " + info["crop"] +
                     ". The prescription below is in Chinese; an English summary is added in LLM mode.")
    return "\n".join(lines)

def llm_polish(info, confidence=None, features=None, lang="zh"):
    """护栏: 仅把事实JSON改写为通俗报告; 双层防幻觉(prompt铁律+输出侧确定性校验)。
    lang=en时附英文摘要。输出若检出未落地事实(药名/数字), 整段回退确定性模板。"""
    facts = template_report(info, confidence, features)
    extra = ("\n另外在报告末尾附上英文摘要(English summary, 80词内, 保留药名拼音/通用名)。"
             if lang == "en" else "")
    out = llm.chat([
        {"role": "system", "content":
         "你是植保助手禾医。把给定事实改写成面向农户的通俗报告(250字内)。"
         "铁律: 只允许使用给定事实中出现过的信息; 禁止补充事实之外的任何药名、剂量、"
         "天数、温度、百分比、防治措施——即使你认为它们在农业上是对的, 也一律不许出现。"
         "原话没有的, 一个字都不能加。保留全部药名与数字(一字不改); "
         "报告首行必须完整保留【诊断】行中的规范病害名称(如【诊断】番茄晚疫病, 一字不改); "
         "末尾原样保留「来源: KB:...」行。" + extra},
        {"role": "user", "content": facts}], temperature=0.2)
    if out:
        bad = hallucination_check(out, facts)
        if bad:
            print(f"[HeYi-护栏] LLM输出含{len(bad)}项未落地事实, 回退模板: {bad[:6]}")
            out = None
    if out and "来源: KB:" not in out:
        out += f"\n来源: KB:{info['class_id']}"          # 强制溯源行
    return out or facts


DOSE_HINTS = ("亩", "稀释", "兑水", "用量", "配比", "多少药", "喷多少")

def dose_intent_check(text: str):
    """确定性剂量计算意图: 按单位就近绑定槽位(亩→面积, 克/ml→制剂用量, 倍→稀释倍数)。
    计算外包原则: 数值由确定性工具产生, 不经模型。"""
    if not any(h in text for h in DOSE_HINTS):
        return None
    area = dose = dil = None
    for m in __import__("re").finditer(
            r"([+-]?\d+(?:\.\d+)?)\s*(亩|克|ml|毫升|L|升|倍)?", text,
            flags=__import__("re").IGNORECASE):
        v, unit = float(m.group(1)), (m.group(2) or "").lower()
        if unit == "亩" and area is None:
            area = v
        elif unit in ("克", "ml", "毫升", "l", "升") and dose is None:
            dose = v
        elif unit == "倍" and dil is None:
            dil = int(v)
    if area is None or dose is None:
        return None
    if area <= 0 or dose <= 0 or (dil is not None and dil <= 0):
        return {"error": "面积、亩用量与稀释倍数须为正数"}
    return {"dose_calc": dose_calc(area, dose, dil if dil is not None else 800),
            "note": "数值由确定性工具计算，非模型生成"}

def diagnose(user_text="", image_result=None, lang="zh"):
    """诊断流。image_result: image_diagnose工具返回(dict)或None。"""
    query = (user_text or "").strip()
    unclear_note = None
    if image_result and image_result.get("verdict") == "unclear":
        c = (image_result.get("top") or {}).get("confidence", 0)
        # 两类 unclear 的成因与处置完全不同，必须分开说：
        #   low_confidence  = 图糊/早期病斑 → 建议重拍；
        #   health_gate_flag = 分类器说"健康"但健康门判出病害信号 → 是漏诊兜底，绝不能回"无需处理"。
        flagged = image_result.get("unclear_reason") == "health_gate_flag"
        p_dis = (image_result.get("health_gate") or {}).get("p_disease")
        lead = (f"模型初判为健康叶片，但通用健康门检出病害信号（P(病害)="
                f"{float(p_dis or 0):.2f}，阈值 {HEALTH_GATE_T}），已按漏诊兜底转人工复核。"
                if flagged else
                "未检出明确病斑特征（识别置信度 " + f"{c*100:.1f}%，低于可信门槛）。")
        # M5: 图像不明确但用户附有文字时，不丢弃文字线索——继续走文字诊断流并附注
        if not query:
            return {"mode": "kb-template",
                    "answer": (lead + chr(10)
                               + "可能原因：光照/角度/病斑早期。建议：①3天后复拍对比；"
                                 "②补拍病斑特写；③若田间大面积异常，联系当地植保站。"),
                    "refs": [], "escalation": None}
        unclear_note = ("⚠ " + lead + "以下按文字描述判断。\n")
    if image_result and image_result.get("top"):
        top = image_result["top"]
        cls = top.get("class_id") or top.get("class_name")     # 兼容本地/端点两种键
        query = (query + " " + cls).strip()
        confidence = top.get("confidence")
    else:
        confidence = None
    hits = kb_search(query or user_text, topk=2)
    if not hits:
        return {"mode": "kb-template",
                "answer": (("⚠ 图像不明确，" if unclear_note else "")
                           + "知识库暂无匹配内容，建议联系当地植保站。")
                + (("\n" + unclear_note) if unclear_note else ""),
                "refs": [], "escalation": None}
    top = (image_result or {}).get("top") or {}
    class_id = top.get("class_id") or top.get("class_name") or hits[0]["class_id"]
    class_id = bridge_class_id(class_id)          # 模型命名空间 -> 知识库命名空间
    info = get_prescription(class_id)
    if not info:
        class_id = hits[0]["class_id"]            # 检索兜底, 两者保持一致(见 L1)
        info = get_prescription(class_id)
    features = image_result.get("features_text") if image_result else None
    report = (llm_polish(info, confidence, features, lang) if llm.enabled
             else template_report(info, confidence, features, lang))
    card = escalation_card(info, class_id)
    amber_note = ""
    if card and card not in report:
        report += "\n" + card
    # 二层升级：top1 非高危时，把 top2/3 的高危候选作为黄警附在末尾（不改主结论）。
    if not card:
        amber_note = secondary_risk_note(secondary_high_risk_candidates(image_result))
        report += amber_note
    if unclear_note:
        report = unclear_note + report
    # 闭集外提示：图片与该作物体系的特征中心距离过大 → 本结论可能不适用。
    # 放在最前（比"复核提示"更优先），因为"整个作物都不在支持范围"比"另有个高危候选"更根本。
    ood_note = out_of_scope_note(image_result)
    if ood_note:
        report = ood_note + report
    audit = audit_answer(report, info["class_id"], kb)
    if not audit["pass"]:
        # 事实复核是最终门：LLM 文本与处方条目不一致时，返回并留存确定性 KB 模板。
        print("[HeYi-护栏] 答案未通过处方审计，已回退到知识库模板")
        # 图像描述由模型另行估计，不能随着 KB 模板被误标为“来自 KB”。
        report = template_report(info, confidence, None, lang)
        if card:
            report += "\n" + card
        elif amber_note:
            report += amber_note
        if unclear_note:
            report = unclear_note + report
        if ood_note:
            report = ood_note + report
        audit = audit_answer(report, info["class_id"], kb)
        audit["note"] = "原回答未通过处方审计，已回退到知识库模板"
    rec = record(info["class_id"], confidence, report)
    return {"mode": "llm" if llm.enabled else "kb-template",
            "answer": report, "refs": [info["class_id"]] + [h["class_id"] for h in hits[1:]],
            "escalation": card, "record_id": rec["record_id"], "audit": audit}

def qa(question):
    hits = kb_search(question, topk=2)
    # 健康/背景类命中 → 确定性模板直答（结论本身即"无需处理"，无需 LLM 组织语言；
    # 且避免 LLM 把明确的"无需处理"误判为"片段不足"而回退无匹配话术——case14 实测问题）
    if hits:
        best0 = kb.get(hits[0]["class_id"]) or {}
        if best0.get("severity") in ("无", "-", None) or "healthy" in hits[0]["class_id"]:
            return {"mode": "kb-template",
                    "answer": (f"根据知识库，您描述的情况最接近『{best0.get('name_cn')}』:\n"
                               f"· 症状: {best0.get('symptoms')}\n"
                               f"· 处置: {best0.get('treatment')}\n"
                               f"来源: KB:{hits[0]['class_id']}"),
                    "refs": [h["class_id"] for h in hits]}
    if llm.enabled and hits:
        ctx = "\n".join(json.dumps(h, ensure_ascii=False) for h in hits)
        ans = llm.chat([
            {"role": "system", "content":
             "你是植保助手禾医。只依据知识库片段回答; 片段不足时固定回复「知识库暂无匹配内容，建议联系当地植保站」。"
             "铁律: 禁止补充片段之外的任何药名、剂量、天数、温度、百分比——即使你认为它们在农业上是对的。"
             "原话没有的, 一个字都不能加。回答末尾列出引用类ID。"},
            {"role": "user", "content": f"知识库片段:\n{ctx}\n\n问题: {question}"}], temperature=0.2)
        if ans:
            bad = hallucination_check(ans, ctx)
            if bad:
                print(f"[HeYi-护栏] QA输出含{len(bad)}项未落地事实, 回退模板: {bad[:6]}")
                ans = None
        if ans:
            return {"mode": "llm", "answer": ans, "refs": [h["class_id"] for h in hits]}
    if hits:
        best = kb.get(hits[0]["class_id"])
        return {"mode": "kb-template",
                "answer": (f"根据知识库，您的问题最接近『{best['name_cn']}』:\n"
                           f"· 症状: {best['symptoms']}\n"
                           f"· 防治: {best['treatment']}\n"
                           f"来源: KB:{best['class_id']}"),
                "refs": [h["class_id"] for h in hits]}
    return {"mode": "kb-template", "answer": "知识库暂无匹配内容，建议联系当地植保站。", "refs": []}

def stream_events(user_text="", image_result=None):
    """SSE事件流: route → source → escalation → answer(分块)。LLM模式answer单事件。"""
    if image_result and (image_result.get("top") or image_result.get("status") == "ok"):
        result, flow = diagnose(user_text, image_result), "diagnose"
    else:
        result, flow = route(user_text)
        if flow == "dose":
            yield json.dumps({"event": "answer", "text": result["answer"]}, ensure_ascii=False)
            return
    yield json.dumps({"event": "route", "flow": flow, "mode": result.get("mode")}, ensure_ascii=False)
    yield json.dumps({"event": "source", "refs": result.get("refs", [])}, ensure_ascii=False)
    if result.get("escalation"):
        yield json.dumps({"event": "escalation", "text": result["escalation"]}, ensure_ascii=False)
    ans = result.get("answer", "")
    step = max(1, len(ans) // 5)
    for i in range(0, len(ans), step):
        yield json.dumps({"event": "answer", "text": ans[i:i + step]}, ensure_ascii=False)
    if result.get("record_id"):
        yield json.dumps({"event": "record", "record_id": result["record_id"]}, ensure_ascii=False)

# ── 置信度门槛（pd_v3 452 原图级留出集实测；证据 new/results/policy_v7_online.json，方法见 new/docs/20）
#   旧注释写的是"校准于 AgML corn 4188 张"——那是玉米二分类场景的门槛，与 27 类主口径不同源，已更正。
#   · 只靠全局守门：τ=0.78 时高危漏诊 6.14%→0.00%，但 60.18% 的图片要转人工，产品上不可用；
#   · 守门 + 定向健康门：τ=0.15 + t=0.81 → 人工复核只占 2.65%，高危漏诊 6.14%→3.51%（达标 <5%）。
#   所以线上取三档：conf≥CONF_GATE 直接采信；CONF_REVIEW≤conf<CONF_GATE 采信但标注低置信并
#   对高危类追加 VLM 复核；conf<CONF_REVIEW 判 unclear（不再据此开方）。
CONF_GATE = 0.78          # 高置信档（沿用旧名，second_opinion/测试均引用它）
CONF_REVIEW = 0.15        # 低置信下限：低于此一律 unclear 转人工
HEALTH_GATE_T = 0.81      # 健康门阈值（policy_select.py 在 val(1714) 上选，固化进权重）

# 高危类先验加权（代价敏感决策）。在 val(1714) 上选点后固化为 0.6：
#   test(452) top1 保持 69.03% 不变、高危召回 59.65%→62.28%、"病判成健康" 6.14%→5.26%。
# 即：不牺牲总精度，把排序往"宁可多报高危"方向推一点。默认开启（纯增益），
# 设为 HEYI_RISK_PRIOR=0 可回到未加权排序，便于对照复现。
RISK_PRIOR_W = float(os.environ.get("HEYI_RISK_PRIOR", "0.6"))


def apply_risk_prior(predictions):
    """对高危类做 log-概率加权的重排（代价敏感决策）。

    实测（test 452）：w=0.6 时总精度不变（69.03%），高危召回 59.65%→62.28%、
    "病判成健康" 6.14%→5.26%。前提是 predict 返回的是**归一化概率**（vision.predict 用 softmax），
    这里在 log 域加权后重新归一化，保证输出仍是合法的概率分布。
    w<=0 时原样返回（对照复现路径）。
    """
    if RISK_PRIOR_W <= 0 or not predictions:
        return predictions
    try:
        logged = [(p, math.log(max(float(p.get("confidence") or 0.0), 1e-12))
                   + (RISK_PRIOR_W if is_high_risk(p.get("class_id"), get_prescription(p.get("class_id")))
                      else 0.0))
                  for p in predictions]
        m = max(v for _, v in logged)
        ws = [math.exp(v - m) for _, v in logged]
        s = sum(ws) or 1.0
        out = [dict(p, confidence=round(w / s, 4)) for (p, _), w in zip(logged, ws)]
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out
    except Exception as e:
        # 加权只是排序偏好，不能因为一个意外把整条诊断打挂
        print("[HeYi] risk prior skipped:", e)
        return predictions

# SSRF 防护统一走 retrieval/risk_policy.url_safe（单源，上方以 _url_safe 别名引入）；
# 此处曾复制过一份同逻辑的本地实现，已删除（F811：与导入别名重复定义）。

def image_diagnose(image_bytes=b"", image_url="", image_base64="", with_gradcam=False):
    """图像诊断工具(三级): ①本地视觉底座(v7, 27类, CPU) ②远程端点 ③降级提示。
    字节流优先于URL/base64, 规避服务端SSRF面。"""
    data = image_bytes or b""
    if not data and image_base64:
        # 非法 base64 必须在这里就变成明确的入参错误：原先让 binascii.Error 冒到路由层，
        # 客户端收到 500（一个"图像解码失败"的 400 本该由我们自己给出）。
        try:
            data = base64.b64decode(image_base64)
        except Exception:
            return {"status": "error", "detail": "image_base64 不是合法 base64"}
    if data and VISION_OK:
        try:
            r = local_vision.predict(data)
            r["predictions"] = apply_risk_prior(r["predictions"])
            top = r["predictions"][0]
            # 玉米健康/病害二分类门(99.91%): 健康玉米不再被强行判为病害
            # ⚠️ 2026-10-17 隔离降级：玉米健康门探针绑定 best_v3_hr 骨干，缺失/失配会抛异常；
            # 该异常必须只降级「门」本身（跳过健康判定），绝不可拖垮整条视觉诊断。
            if top["class_id"].startswith("Corn___"):
                g = None
                try:
                    g = local_vision.corn_gate(data)
                except Exception as ge:
                    print("[HeYi-vision] corn_gate 降级(不影响主诊断):", ge)
                if g is not None and g["healthy"] and g["confidence"] >= 0.90:
                    # 不在这里写留痕：调用方 route() 会为本条诊断写唯一记录，
                    # 这里再写一次会让"一次拍照产生两条留痕"，/export 取到的也是重复条目。
                    #
                    # ⚠️ 2026-10-27 修复 top 与 predictions 不自洽：门命中后只改了 top，
                    # predictions[0] 仍是分类器原来的病类（实测 health 玉米图 top=Corn___healthy
                    # 而 predictions[0]=Common_rust 0.62）。下游二层升级按 predictions 判断，
                    # 会据此给出"高危候选"黄警——把已经过门确认的健康叶说成有高危风险。
                    # 这里把门结论同步进 predictions 头部，保证两条视图一致。
                    # 门已把结论定为"健康"，OOD（闭集外）标记必须同步清掉：
                    # OOD 由 classify 单独算出、不看门；实测演示图 Corn___healthy_field_sample.jpg
                    # 的 max_center_sim=0.4421 < 0.50，会在健康门已确认健康后仍弹
                    # "与禾医范围差异较大、结论可能不适用"，与门结论自相矛盾（答辩现场可见）。
                    # 已知类 n=452 的 p5 就是 0.4504，单张低相似度不足以否决门的高置信结论。
                    return {"status": "ok", "engine": r["engine"] + "+corn_gate",
                            "latency_ms": r["latency_ms"], "verdict": "healthy",
                            "conf_gate": CONF_GATE, "gate": g,
                            "top": {"class_id": "Corn___healthy",
                                    "confidence": g["confidence"],
                                    "kb_source": "KB:Corn___healthy"},
                            "predictions": [{"class_id": "Corn___healthy",
                                             "confidence": round(float(g["confidence"]), 4)}],
                            "ood": _ood_suppressed(r.get("ood"), g["confidence"]),
                            "ensemble": bool(r.get("ensemble")),
                            "dino_fused": bool(r.get("dino_fused")),
                            "plantnet_fused": bool(r.get("plantnet_fused")),
                            "routed": r.get("routed", "general"),
                            "coverage_note": "27类输出空间(PlantDoc协议)+玉米健康门"}
            conf = float(top.get("confidence") or 0.0)
            is_healthy_pred = str(top["class_id"]).endswith("___healthy")
            # 通用健康门：只对"分类器判成健康"的图片复核（27类全域, val AUC 0.9845 / test acc 95.35%）。
            # 判成健康是最危险的方向（漏诊→农户不施药），所以这一支必须单独兜；
            # 判成病害的方向由 KB 唯一事实源 + 高危升级卡兜，不在此处加规则。
            hg = None
            if is_healthy_pred:
                try:
                    hg = local_vision.health_gate(data, threshold=HEALTH_GATE_T)
                except Exception as he:
                    print("[HeYi-vision] health_gate 降级(不影响主诊断):", he)
                    hg = None
            if is_healthy_pred and hg and hg["flagged"]:
                verdict, unclear_reason = "unclear", "health_gate_flag"
            elif conf < CONF_REVIEW:
                verdict, unclear_reason = "unclear", "low_confidence"
            elif is_healthy_pred:
                verdict, unclear_reason = "healthy", None
            else:
                verdict, unclear_reason = "disease", None
            # 闭集外（OOD）判据：与 27 类特征中心的相似度过低 → 这个作物可能根本不在
            # 支持范围内（实测木薯/水稻等会被"强行"归到最近的已知类）。
            # 只标注、不改 verdict 与 top：模型仍给出最接近的病名，但用户能看到"可能不适用"。
            # 例外：健康门已以高置信确认"健康"（verdict=healthy 且未被门报警）时，
            # OOD 标记与门结论冲突，按门的更强证据抑制 OOD 提示（见 _ood_suppressed）。
            ood = r.get("ood") or {}
            if verdict == "healthy" and hg:
                ood = _ood_suppressed(ood, hg.get("confidence"))
            out = {"status": "ok", "engine": r["engine"], "latency_ms": r["latency_ms"],
                   "verdict": verdict, "conf_gate": CONF_GATE, "conf_review_floor": CONF_REVIEW,
                   "confidence": conf,
                   "confidence_tier": "high" if conf >= CONF_GATE else "low",
                   "health_gate": hg, "unclear_reason": unclear_reason,
                   "ood": ood,
                   "ensemble": bool(r.get("ensemble")),
                   "dino_fused": bool(r.get("dino_fused")),
                   "plantnet_fused": bool(r.get("plantnet_fused")),
                   "routed": r.get("routed", "general"),
                   "top": {**top, "kb_source": "KB:" + top["class_id"]},
                   "predictions": r["predictions"],
                   "coverage_note": "27类输出空间(PlantDoc协议)+通用健康门"}
            if with_gradcam:
                g = local_vision.gradcam(data)
                out["heatmap_png_b64"] = g["heatmap_png_b64"]
            return out
        except Exception as e:
            print("[HeYi-vision] local failed:", e)
    if IMG_ENDPOINT and (image_url or image_base64):
        if image_url and not _url_safe(image_url):
            return {"status": "error", "detail": "image_url not allowed (SSRF guard)"}
        payload = json.dumps({"image_url": image_url, "image_base64": image_base64}).encode()
        req = urllib.request.Request(IMG_ENDPOINT, data=payload, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode())
            if out.get("top"):
                out["features_text"] = "识别引擎: " + str(out.get("engine", "-")) + "，top1=" + str(out["top"].get("name_cn"))
            return out
        except Exception:
            pass
    return {"status": "endpoint_unavailable",
            "hint": "识别底座未加载且端点未配置。请改用文字描述症状。"}

def vlm_review_needed(image_result):
    """VLM 第二意见的触发条件（成本控制 + 只兜危险方向）。

    线上口径下 60% 的图片置信度低于 0.78，若无差别触发就会每图一次 VLM 调用（延迟+费用
    都不可接受）。实测漏诊集中在"判成健康"一支，所以只对两类样本触发：
      ① 判健康但健康门报警（已 unclear）——VLM 描述症状帮人工判断；
      ② 判病害、置信度落在低档且类属高危清单——错判代价最高，值得花一次复核。
    """
    if not image_result or image_result.get("status") != "ok":
        return False, None
    if image_result.get("unclear_reason") == "health_gate_flag":
        return True, "health_gate_flag"
    if (image_result.get("verdict") == "disease"
            and image_result.get("confidence_tier") == "low"
            and is_high_risk((image_result.get("top") or {}).get("class_id", ""))):
        return True, "low_conf_high_risk"
    return False, None


# 留痕同一事实源：默认 app/records.jsonl，可用 HEYI_RECORDS_PATH 指向共享文件。
# 历史缺陷：agentarts/mcp_server.py 另写 agentarts/records.jsonl，而 /export 只读
# app/records.jsonl —— 经平台 MCP 工具留下的记录永远不会出现在导出报告里，
# "拍照→诊断→开方→留痕"闭环在平台侧实际是断的。现在两侧都解析这同一个函数。
def records_path():
    """留痕文件的唯一解析入口（env 优先，其次模块常量）。

    模块级 RECORDS_PATH 保留为可被 monkeypatch 的覆盖点（tests/conftest.py 依赖它
    把测试写入重定向到 tmp_path）；env HEYI_RECORDS_PATH 供同机多进程/平台侧共享同一文件。
    """
    return os.environ.get("HEYI_RECORDS_PATH") or RECORDS_PATH


RECORDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.jsonl")
import threading as _threading
_RECORDS_LOCK = _threading.Lock()

def record(class_id, confidence, report):
    import time, uuid
    rid = uuid.uuid4().hex[:12]
    line = json.dumps({"record_id": rid, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "class_id": class_id, "confidence": confidence,
                       "report": report}, ensure_ascii=False) + chr(10)
    # 追加写必须串行：uvicorn 线程池并发下交错写会产出半行 JSON，
    # 而一条坏行会让 /records、/export 整页 500（留痕是答辩主推的闭环，不能坏在这里）。
    with _RECORDS_LOCK:
        with open(records_path(), "a", encoding="utf-8") as f:
            f.write(line)
    return {"record_id": rid}

def route(user_text="", image_result=None, lang="zh"):
    """意图路由: 图片→诊断流; 命中病害类→诊断流(处方+升级卡); 健康/背景/未命中→问答流。"""
    if image_result and (image_result.get("top") or image_result.get("status") == "ok"):
        return diagnose(user_text, image_result, lang), "diagnose"
    if image_result and image_result.get("status") in ("endpoint_unavailable", "error"):
        return {"mode": "degraded", "answer": image_result.get("hint", "图像诊断暂不可用，请用文字描述症状。"),
                "refs": [], "escalation": None}, "degraded"
    # 输入长度护栏：与检索层同一上限（MAX_QUERY_CHARS）。超长输入的护栏正则虽是线性，
    # 但"问题"会原样进入 LLM prompt 与检索查询，入口截断让所有下游路径都有确定的界。
    q = (user_text or "").strip()[:MAX_QUERY_CHARS]
    # 输入侧护栏：未知/虚假农药 → 拒绝给用法（先于剂量计算与检索）
    unknown = unknown_drug_check(q)
    if unknown:
        return {"mode": "unknown-drug", "answer": unknown_drug_reply(unknown),
                "refs": [], "escalation": None}, "unknown-drug"
    d = dose_intent_check(q)
    if d:
        return {"mode": "tool-dose", "answer": json.dumps(d, ensure_ascii=False), "refs": []}, "dose"
    hits = kb_search(q, topk=2) if q else []
    top = hits[0]["class_id"] if hits else ""
    info = get_prescription(top) if top else None
    is_disease = bool(info) and info.get("severity") not in ("无", "-", None)                  and "Background" not in top and "healthy" not in top
    if is_disease:
        return diagnose(q, lang=lang), "diagnose"
    return qa(q), "qa"
