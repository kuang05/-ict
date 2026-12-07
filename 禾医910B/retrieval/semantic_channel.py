# -*- coding: utf-8 -*-
"""
语义通道: BGE-small-zh-v1.5 (512维, 本地推理, 无需GPU)
======================================================
模型: models/bge-small-zh-v1.5/ (经 hf-mirror 下载, Apache-2.0)
作用: 弥补 lexical bigram 的语义边界("叶发黄"↔"黄化"无需同义词表即可对齐)
接入: hybrid_kb.py 的 RRF 第四通道; 模型缺席时优雅降级(三通道照常)。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "models", "bge-small-zh-v1.5")
KB_PATH = os.path.join(HERE, "..", "agentarts", "knowledge", "kb_plant_disease.jsonl")

class SemanticChannel:
    def __init__(self, model_dir=MODEL_DIR, kb_path=KB_PATH):
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"模型目录不存在: {model_dir}")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_dir)
        self.ids, self.texts = [], []
        with open(kb_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.ids.append(r["id"])
                self.texts.append(r["text_block"])
        self.emb = self.model.encode(self.texts, normalize_embeddings=True,
                                     show_progress_bar=False)

    def search(self, query: str, topk: int = 3):
        qv = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scored = []
        for cid, vec in zip(self.ids, self.emb):
            dot = float((qv * vec).sum())          # 已归一化, 点积即余弦
            if dot > 0:
                scored.append((cid, round(dot, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:topk]

if __name__ == "__main__":
    ch = SemanticChannel()
    for q in ["番茄叶片背面有紫灰色霉层怎么办", "柑橘红鼻子果还有救吗", "叶发黄卷起来"]:
        print(q, "->", ch.search(q, 2))
