# -*- coding: utf-8 -*-
"""确定性校验诊断输出是否受对应知识库条目支持。"""
import re
import unicodedata

DRUG_MARKS = ("药", "剂", "乳油", "悬浮剂", "可湿性粉剂", "微乳剂", "水剂")

# 这些固定语句由 template_report() 输出，不是某一处方中的剂量或治疗事实。
# 只有完整句子精确匹配时才能豁免；同行多写的内容仍逐句检查。
_APPROVED_ADVISORIES = frozenset((
    "安全提示:施药时佩戴防护用具并遵守安全间隔期,禁止超量使用",
    "安全提示:本次判定无需施药;若田间新发病斑,按上方处置用药并遵守安全间隔期",
    "本次判定无需施药",
    "若田间新发病斑，按上方处置用药并遵守安全间隔期",
))
_DOSE_RE = re.compile(
    r"(?<![a-z])\d+(?:\.\d+)?\s*(?:kg|mg|ml|ppm|m²|°c|℃|波美度|公顷|平方米|"
    r"千克|毫克|毫升|分钟|小时|星期|倍液|克|公斤|升|亩|斤|天|日|周|次|遍|年|月|%|倍|g|l)",
    re.IGNORECASE,
)
_SOURCE_LINE_RE = re.compile(r"来源\s*[:：]\s*KB:[\w.()\-]+", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"模型置信度\s*\d+(?:\.\d+)?\s*%")


def _normalized_text(text):
    return unicodedata.normalize("NFKC", str(text or ""))


def _c2grams(text):
    normalized = _normalized_text(text)
    cs = re.findall(r"[\u4e00-\u9fff]", re.sub(r"[（）()①-⑩\s]", "", normalized))
    return {cs[i] + cs[i + 1] for i in range(len(cs) - 1)}


def _audit_result(passed, coverage=None, foreign=None, note=None):
    """稳定的 MCP/local 响应形状；未知或不完整事实默认拒绝通过。"""
    result = {"pass": bool(passed), "coverage": coverage, "foreign_claims": list(foreign or [])}
    if note:
        result["note"] = note
    return result


def _sentences(text):
    for line in _normalized_text(text).splitlines():
        for sentence in re.split(r"[。！？!；;]+", line):
            sentence = sentence.strip(" \t\r\n，,：:")
            if sentence:
                yield sentence


def audit_answer(answer: str, class_id: str, kb) -> dict:
    """核实治疗覆盖度与处方中的药剂/剂量事实；无法核实知识库时失败关闭。

    类别不能为空，也不能用另一条有效知识库记录替代。``coverage`` 核实治疗条目
    是否体现在答案中；含剂型或计量单位的句子使用本类别知识库字段进行事实核验。
    """
    if not isinstance(answer, str) or not answer.strip():
        return _audit_result(False, note="回答为空或格式无效")
    if not isinstance(class_id, str) or not class_id.strip():
        return _audit_result(False, note="知识库类别缺失，未能核验回答")
    try:
        info = kb.get(class_id)
    except Exception:
        return _audit_result(False, note="知识库读取失败，未能核验回答")
    if not isinstance(info, dict):
        return _audit_result(False, note="知识库没有该类别，未能核验回答")

    grounded = " ".join(
        str(info.get(key, "") or "")
        for key in ("symptoms", "conditions", "prevention", "treatment", "risk_if_untreated")
    )
    kb_grams = _c2grams(grounded)

    # 治疗覆盖度：每个有效分句至少有 34% 的中文双字组出现在答案中。
    treatment = str(info.get("treatment", "") or "").strip()
    segments = [part.strip() for part in re.split(r"[；;。]+", treatment) if len(part.strip()) >= 6]
    if not treatment:
        coverage = 0.0
    elif not segments:
        # 有内容但只有短文本（如“无需处理”）时无需伪造覆盖要求。
        coverage = 1.0
    else:
        answer_grams = _c2grams(answer)
        covered = sum(
            bool(segment_grams)
            and len(segment_grams & answer_grams) / len(segment_grams) >= 0.34
            for segment in segments
            for segment_grams in [_c2grams(segment)]
        )
        coverage = round(covered / len(segments), 3)

    foreign = []
    for sentence in _sentences(answer):
        evidence_sentence = _CONFIDENCE_RE.sub("", sentence).strip(" ，,：:")
        # 来源行整体仅在其确实是单独的引用行时跳过。
        if _SOURCE_LINE_RE.fullmatch(evidence_sentence):
            continue
        # 只豁免上方模板生成的固定安全说明；任何扩写、编号或额外句子均照常审计。
        if evidence_sentence in _APPROVED_ADVISORIES:
            continue
        if not evidence_sentence:
            continue
        if not any(mark in evidence_sentence for mark in DRUG_MARKS) and not _DOSE_RE.search(evidence_sentence):
            continue
        grams = _c2grams(evidence_sentence)
        overlap = len(grams & kb_grams) / len(grams) if grams else 0.0
        if overlap < 0.2:
            foreign.append(sentence[:60])

    result = _audit_result(coverage >= 0.6 and not foreign, coverage, foreign)
    return result
