# -*- coding: utf-8 -*-
"""禾医 · 风险策略单源（Single Source of Truth）

高危病害口径（训练侧代价敏感加权 = 决策侧升级卡）与 27→39 知识库桥接的唯一权威定义。
app/agent_core.py 与 agentarts/mcp_server.py 必须从本模块 import，禁止各自复制。

依据：docs/17 §三（贝叶斯风险重加权）；kb_alias_27to39.json（桥接映射，tests/test_kb_bridge.py 校验）。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(os.path.dirname(HERE), "agentarts", "knowledge")

HIGH_RISK_HINTS = ("极高", "毁灭性", "无药可治", "无根治", "暴发")

# severity 是自由文本而非枚举（实测 9 种措辞："高" / "中高" / "极高（暴发性）"
# / "极高（毁灭性检疫病害，无药可治）" …）。靠子串匹配会漏掉裸"高"：
# 同为 severity="高" 的 Apple___Black_rot / Rice___Leaf_Blast 曾不被判高危，
# 而 Corn___Northern_Leaf_Blight 仅因在显式清单里才为 True —— 口径自相矛盾。
# 这里把"至少高"单列为前缀判定。
HIGH_RISK_SEVERITY_PREFIXES = ("极高", "高")

# 训练侧 train_field_v3.py --high-risk-weight 的同类清单（与 best_v3*_train_record.json 一致）
HIGH_RISK_CLASSES = frozenset({
    "Corn___Northern_Leaf_Blight",
    "Potato___Late_blight",
    "Tomato___Late_blight",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
})

# 决策侧为训练侧的"安全冗余超集"：病毒类病原不可治、须强制升级，
# 即使该类尚未进入训练加权清单（如 KB 中木薯病毒类）。
VIRUS_ESCALATION_EXTRA = ("Cassava___Mosaic_Disease",
                          "Cassava___Brown_Streak_Disease",
                          "Cassava___Green_Mottle")


def _load_bridge():
    p = os.path.join(KNOWLEDGE_DIR, "kb_alias_27to39.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f).get("classes27_to_kb", {})
    return {}


# 识别模型输出命名空间 -> 知识库条目 id（当前为恒等映射，结构先行为后）
BRIDGE_27TO39 = _load_bridge()


def bridge_class_id(class_id: str) -> str:
    """把任意模型/端点输出的类名映射到知识库命名空间；未知则原样返回。"""
    return BRIDGE_27TO39.get(class_id, class_id)


def is_high_risk(class_id: str, info: dict = None) -> bool:
    """统一高危判定：①显式清单 ②severity 分级 ③风险文本提示词 ④病毒类病原 ⑤病毒冗余清单。"""
    if class_id in HIGH_RISK_CLASSES:
        return True
    if class_id in VIRUS_ESCALATION_EXTRA:
        return True
    if not info:
        return False
    sev = str(info.get("severity") or "").strip()
    if sev.startswith(HIGH_RISK_SEVERITY_PREFIXES):
        return True
    blob = " ".join(str(info.get(k, "")) for k in
                    ("severity", "pathogen", "treatment", "risk_if_untreated"))
    if any(h in blob for h in HIGH_RISK_HINTS):
        return True
    return "病毒" in str(info.get("pathogen", ""))


def escalation_text(info: dict) -> str:
    return ("⚠ 高危提示：" + info["risk_if_untreated"] +
            " 建议立即隔离病株/病区，并联系当地植保站确认处置方案。")


def url_safe(u: str) -> bool:
    """SSRF 防护: 仅允许公网 http/https, 拒绝内网/回环/保留地址。"""
    import ipaddress
    import socket
    from urllib.parse import urlparse
    try:
        p = urlparse(u)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        for inf in socket.getaddrinfo(p.hostname, None):
            ip = ipaddress.ip_address(inf[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except Exception:
        return False
