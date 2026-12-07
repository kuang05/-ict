# -*- coding: utf-8 -*-
"""禾医知识库(本地对照实现): 委托混合检索(HybridKB)。
混合检索 = 查询扩展(农业同义词表) + BM25式IDF加权(bigram) + 名称/全文双通道 RRF 融合。
学习来源: GitHub agri-rag-agent(BM25+向量+RRF, 引用台账)、Chat Demeter(RAG诊断)。"""
import math, os, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))

from hybrid_kb import HybridKB, MAX_QUERY_CHARS  # noqa: E402,F401  (MAX_QUERY_CHARS 经此再导出给 agent_core)


def dose_calc(area_mu, dose_per_mu, dilution=800):
    """校验剂量计算输入和中间结果的有限性，再交给确定性单位换算。"""
    values = (area_mu, dose_per_mu, dilution)
    try:
        if any(isinstance(value, bool) for value in values):
            raise ValueError("数值不能是布尔值")
        area, dose, factor = (float(value) for value in values)
        if not all(math.isfinite(value) and value > 0 for value in (area, dose, factor)):
            raise ValueError("数值必须为正的有限数")
        total = area * dose
        water = total * factor / 1000
        if not math.isfinite(total) or not math.isfinite(water):
            raise ValueError("计算结果超出有效数值范围")
    except (TypeError, ValueError, OverflowError):
        return {"error": "面积、亩用量与稀释倍数须为正的有限数值"}
    return HybridKB.dose_calc(area, dose, factor)

class KB(HybridKB):
    """兼容旧接口的别名包装。"""

# 会话记忆(多轮): 每会话最近6轮, 用于省略式追问。
# SESSIONS 总量必须有界：session_id 由客户端提供，公开端点上不设上限就是
# 无界内存增长（每条恶意 session_id 永久占一份 dict 条目）。LRU 上限 512 个
# 会话，淘汰最久未触碰者；并发读写由进程内锁串行化（uvicorn 线程池）。
SESSIONS = {}
_SESSIONS_LOCK = threading.Lock()
SESSIONS_MAX = 512

def remember(session_id: str, q: str, a: str, keep: int = 6):
    with _SESSIONS_LOCK:
        sess = SESSIONS.pop(session_id, [])          # pop+重插 = LRU 触碰
        sess.append((q, a))
        SESSIONS[session_id] = sess[-keep:]
        while len(SESSIONS) > SESSIONS_MAX:
            SESSIONS.pop(next(iter(SESSIONS)))       # dict 保序, 队首即最久未用

def context_expand(session_id: str, question: str) -> str:
    """短追问(<12字)自动带上前一轮主题, 例如'那这种药要打几次'。"""
    with _SESSIONS_LOCK:
        sess = SESSIONS.pop(session_id, None)        # pop+重插: 追问也算"使用", 须刷新 LRU 位次
        if sess is None:
            return question
        SESSIONS[session_id] = sess
        if sess and len(question) < 12:
            return sess[-1][0] + " " + question
    return question
