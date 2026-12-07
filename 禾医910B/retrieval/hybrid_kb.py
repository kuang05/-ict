# -*- coding: utf-8 -*-
"""
禾医检索升级: 混合检索(BM25式bigram计数 + 名称加权) + 农业同义词扩展 + RRF融合
==============================================================================
学习自 GitHub 同类工作(agri-rag-agent 的 BM25+向量+RRF; 混合检索专有名词精确匹配):
  1. 查询扩展: 口语→术语对齐("红鼻子果"→黄龙病, "烂果"→黑腐病, "白粉"→白粉病 ...)
  2. BM25式打分: bigram 计数 × IDF 加权(名称字段加权)
  3. RRF融合: 名称通道与全文通道独立排序后倒数排名融合
本模块被 app/knowledge_base.py 与 agentarts/mcp_server.py 共享。
"""
import json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(HERE, "..", "agentarts", "knowledge", "kb_plant_disease.jsonl")

# 语义通道在 RRF 里的权重。实测（30 条标注用例）：满权 1.0 会把 2 个用例挤出 r1
# （MRR 0.9833→0.9667），0.2 是不劣化标注集的最大权重；语义通道定位是补 lexical
# 盲区（口语/无术语查询）而非主导排序，故降权融合。
SEMANTIC_RRF_WEIGHT = 0.2

# 检索查询长度上限。实测 10 万字符的恶意 question 会让 phrase 奖励循环
# （O(len×51) 条 blob 的子串扫描）跑 20s+，单请求就能占死一个 worker；
# 语料侧合法问题最长 31 字（evaluation/cases.jsonl），512 字给足 16 倍余量，
# 截断对一切真实输入无感。app/agent_core.route 的输入侧护栏共用该常量。
MAX_QUERY_CHARS = 512

# 农业领域同义词/口语对齐表（查询扩展）—— 持续维护
SYNONYMS = {
    "红鼻子果": "黄龙病 柑橘红鼻子果",
    "红鼻子": "黄龙病",
    "果面黑麻疹": "轮纹病 黑麻疹",
    "白粉": "白粉病 粉状霉斑",
    "霉层": "霉斑 绒状霉层",
    "烂果": "黑腐病 软腐 僵果",
    "僵果": "黑腐病 僵果",
    "卷叶": "卷曲 黄化曲叶",
    "小孔": "穿孔",
    "穿孔": "穿孔病",
    "锈粉": "锈病 孢子堆",
    "红蜘蛛": "二斑叶螨",
    "靶斑": "同心轮纹 靶斑",
    "鱼目斑": "斑枯病 鱼目",
    "萎蔫": "萎蔫 细菌性枯萎",
    "花叶": "花叶病毒",
    "霜霉": "霜霉病 霉层",
    "流胶": "流胶病 溃疡",
    "疮痂": "疮痂病 细菌性斑点",
    "毁棚": "番茄晚疫病 毁棚 大棚暴发",
    "针尖大小": "二斑叶螨 红蜘蛛 刺吸斑",
    "丝网": "二斑叶螨 红蜘蛛",
    "同心轮纹容易穿孔": "靶斑病 易穿孔",
    "轮纹容易穿孔": "靶斑病",
    "落叶": "早期落叶 落叶",
    "黄叶": "黄化 叶片黄化",
    "keeled": "leaf spot",
}

def expand_query(query: str) -> str:
    """同义词扩展: 命中表键则把值拼进查询(不改变原查询语义)。"""
    extras = []
    for k, v in SYNONYMS.items():
        if k in query:
            extras.append(v)
    return query + (" " + " ".join(extras) if extras else "")

def _bigrams(text):
    text = re.sub(r"[\s，。？！,?!·（）()【】]", "", text)
    toks = set(t.lower() for t in re.findall(r"[a-zA-Z]{2,}", text))
    cs = re.findall(r"[\u4e00-\u9fff]", text)
    toks.update(cs[i] + cs[i + 1] for i in range(len(cs) - 1))
    return toks

class HybridKB:
    """混合检索知识库: 名称通道(BM25式) ⊕ 全文通道 → RRF 融合。"""

    def __init__(self, path=KB_PATH):
        self.recs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.recs.append(json.loads(line))
        self.by_id = {r["id"]: r for r in self.recs}
        # 名称通道(高区分度): id+中英文名+作物+别名(同义词表键)
        self._name_docs, self._full_docs = [], []
        name_df, full_df = {}, {}
        FIELD_W = {"symptoms": 1.6, "treatment": 1.5, "prevention": 1.2,
                   "conditions": 0.8, "risk_if_untreated": 0.8}
        for r in self.recs:
            alias = " ".join(k for k in SYNONYMS if r["id"] in SYNONYMS[k] or
                             any(w in r["name_cn"] + r["text_block"] for w in [k]))
            nterms = _bigrams(r["id"] + " " + r["name_cn"] + " " + r["name_en"] + " " + r["crop"] + " " + alias)
            self._name_docs.append((r["id"], nterms))
            for t in nterms:
                name_df[t] = name_df.get(t, 0) + 1
            # 字段加权: 同一 bigram 落在多个字段取最大权重
            fterms = {}
            for fname, w in FIELD_W.items():
                for t in _bigrams(r["fields"].get(fname, "")):
                    fterms[t] = max(fterms.get(t, 0.0), w)
            self._full_docs.append((r["id"], fterms))
            for t, w in fterms.items():
                full_df[t] = full_df.get(t, 0) + 1
        N = len(self.recs)
        self._name_idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in name_df.items()}
        self._full_idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in full_df.items()}
        self._sem = None   # 语义通道懒加载(BGE, 缺席时三通道照常)
        # 第三通道: 字符bigram TF-IDF 余弦向量
        self._tfidf_docs, self._tfidf_idf = [], full_df
        for r in self.recs:
            terms = _bigrams(r["text_block"])
            self._tfidf_docs.append((r["id"], terms))
        self._tfidf_vec = {}
        for cid, terms in self._tfidf_docs:
            tf = {}
            for t in terms:
                tf[t] = tf.get(t, 0) + 1
            vec = {t: (1 + math.log(c)) * self._full_idf.get(t, 1.0) for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vec[cid] = {t: v / norm for t, v in vec.items()}

    def _rank_channel(self, docs, idf, query_terms, k, weighted=False):
        scores = []
        for cid, terms in docs:
            if weighted:
                s = sum(idf.get(t, 0.0) * w for t, w in
                        ((t, terms[t]) for t in query_terms if t in terms))
            else:
                s = sum(idf.get(t, 0.0) for t in query_terms if t in terms)
            if s > 0:
                scores.append((cid, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    # 作物口语别名 → 知识库 crop 字段值
    CROP_ALIAS = {
        "西红柿": "番茄", "圣女果": "番茄", "土豆": "马铃薯", "洋芋": "马铃薯",
        "橘子": "柑橘", "橙子": "柑橘", "柚子": "柑橘", "包谷": "玉米",
        "甜椒": "辣椒（甜椒）", "青椒": "辣椒（甜椒）", "西葫芦": "南瓜（西葫芦）",
        "覆盆子": "树莓",
    }

    def _crop_of_query(self, query: str):
        """从查询中识别作物（支持口语别名与全称/主干双向匹配）。返回 crop 字段值或 None。"""
        for alias, std in self.CROP_ALIAS.items():
            if alias in query:
                return std
        for r in self.recs:
            c = r.get("crop")
            if not c or c == "-":
                continue
            core = re.split(r"[（(]", c)[0]          # "辣椒（甜椒）" → "辣椒"
            if core and core in query:
                return c
        return None

    def search(self, query: str, topk: int = 3):
        query = (query or "")[:MAX_QUERY_CHARS]
        q = expand_query(query)
        qt = _bigrams(q)
        if not qt:
            return []
        name_rank = self._rank_channel(self._name_docs, self._name_idf, qt, topk * 3)
        full_rank = self._rank_channel(self._full_docs, self._full_idf, qt, topk * 3, weighted=True)
        # 连续短语奖励: 查询中的长n-gram(≥4字)精确命中加成
        phrase_bonus = {}
        clean = re.sub(r"[\s，。？！,?!·（）()【】a-zA-Z0-9]", "", q)
        for n in (6, 5, 4):
            for i in range(len(clean) - n + 1):
                phrase = clean[i:i + n]
                for cid, r in self.by_id.items():
                    blob = r["name_cn"] + r["text_block"][:220]
                    if phrase in blob:
                        phrase_bonus[cid] = max(phrase_bonus.get(cid, 0.0), 2.0 + 0.5 * (n - 4))
        if phrase_bonus:
            name_rank = [(cid, sc + phrase_bonus.get(cid, 0.0)) for cid, sc in name_rank]
            name_rank.sort(key=lambda x: x[1], reverse=True)
            full_rank = [(cid, sc + phrase_bonus.get(cid, 0.0)) for cid, sc in full_rank]
            full_rank.sort(key=lambda x: x[1], reverse=True)
        # RRF 融合 (k=60, 标准常数)
        rrf = {}
        for rank, (cid, _) in enumerate(name_rank):
            rrf[cid] = rrf.get(cid, 0) + 1.0 / (60 + rank + 1)
        for rank, (cid, _) in enumerate(full_rank):
            rrf[cid] = rrf.get(cid, 0) + 1.0 / (60 + rank + 1)
        # 第三通道: TF-IDF 余弦
        qtf = {}
        for t in qt:
            qtf[t] = qtf.get(t, 0) + 1
        qvec = {t: (1 + math.log(c)) * self._full_idf.get(t, 1.0) for t, c in qtf.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / qnorm for t, v in qvec.items()}
        cos = []
        for cid, vec in self._tfidf_vec.items():
            small, big = (qvec, vec) if len(qvec) < len(vec) else (vec, qvec)
            dot = sum(v * big.get(t, 0.0) for t, v in small.items())
            if dot > 0:
                cos.append((cid, dot))
        cos.sort(key=lambda x: x[1], reverse=True)
        cos = cos[:topk * 3]
        for rank, (cid, _) in enumerate(cos):
            rrf[cid] = rrf.get(cid, 0) + 1.0 / (60 + rank + 1)
        # 第四通道: 语义(懒加载, 可选)
        try:
            if self._sem is None:
                try:
                    from .semantic_channel import SemanticChannel   # 包内相对导入
                except ImportError:
                    from semantic_channel import SemanticChannel    # 脚本直跑兜底
                self._sem = SemanticChannel()
            for rank, (cid, _) in enumerate(self._sem.search(q, topk * 3)):
                rrf[cid] = rrf.get(cid, 0) + SEMANTIC_RRF_WEIGHT / (60 + rank + 1)
        except Exception as e:
            print("[HeYi-retrieval] semantic channel skipped:", e)
        fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:topk]
        # 作物一致性重排: 查询点明作物时, 同作物的类优先。
        # (修复实测缺陷: "番茄叶片黄绿相间花叶皱缩" 原被 "木薯花叶病" 挤到第 2 位)
        crop_hit = self._crop_of_query(query)
        if crop_hit:
            fused = sorted(fused,
                           key=lambda kv: 0 if self.by_id[kv[0]].get("crop") == crop_hit else 1)
        return [{"class_id": cid, "score": round(sc, 4), "name_cn": self.by_id[cid]["name_cn"]}
                for cid, sc in fused]

    def get(self, class_id: str):
        # 桥接: 识别模型输出命名空间 -> 知识库命名空间（docs/17；kb_alias_27to39.json）
        try:
            from risk_policy import bridge_class_id
            class_id = bridge_class_id(class_id)
        except Exception:
            pass
        r = self.by_id.get(class_id)
        if not r:
            return None
        return {"class_id": r["id"], "crop": r["crop"], "name_cn": r["name_cn"],
                "name_en": r["name_en"], "pathogen": r["pathogen"],
                "severity": r["severity"], **r["fields"]}

    def items(self):
        """全量条目视图（id -> 原始记录）。护栏层的药名词表/病害名锚定依赖它，
        缺这个接口会让那两层静默退化成手写的 46 个药名。"""
        return self.by_id.items()

    # 用药量计算(确定性工具: 数值计算外包给代码, 不让模型"心算")
    @staticmethod
    def dose_calc(area_mu: float, dose_per_mu: float, dilution: int = 800) -> dict:
        """area_mu: 面积(亩); dose_per_mu: 制剂用量(g或ml/亩); dilution: 兑水稀释倍数"""
        if area_mu <= 0 or dose_per_mu <= 0 or dilution <= 0:
            return {"error": "面积/用量/稀释倍数必须为正数"}
        total = round(float(area_mu) * float(dose_per_mu), 2)
        water = round(float(area_mu) * float(dose_per_mu) * float(dilution) / 1000, 2)  # 兑水量=亩数×每亩用量×稀释倍数→升
        return {"total_agent": f"{total} g/ml(制剂)",
                "water_L": f"{water} L",
                "note": "兑水量=面积×每亩制剂用量×稀释倍数；实际以药剂标签为准，禁止超量"}

if __name__ == "__main__":
    kb = HybridKB()
    for q in ["番茄叶片背面有紫灰色霉层怎么办", "柑橘红鼻子果还有救吗",
              "葡萄果子烂成黑色僵果", "玉米锈粉"]:
        hits = kb.search(q, topk=2)
        print(q, "->", [(h["class_id"], h["score"]) for h in hits])
    print(kb.dose_calc(3, 40, 800))
