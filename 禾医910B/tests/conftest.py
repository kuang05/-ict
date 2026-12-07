# -*- coding: utf-8 -*-
"""pytest 全局装置。

为什么需要：留痕 record() 写的是仓库里的 app/records.jsonl，实测每跑一次
tests/test_agent.py 就追加 5 行真实记录——答辩演示用的留痕样本会被测试数据污染，
/export 取到的也是假条目。所有测试一律把写入重定向到 tmp_path。
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("app", "retrieval"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 预热开关（app/main.py lifespan）：测试一律关闭——全量用例不需要 90MB 权重与 BGE
# 向量编码的热身，且预热线程会让"懒加载降级"类断言变得不确定。必须在任何测试
# 模块 import main 之前生效，conftest 先于用例模块加载，正好满足。
os.environ.setdefault("HEYI_PRELOAD", "0")

REAL_RECORDS = os.path.join(ROOT, "app", "records.jsonl")


@pytest.fixture(autouse=True)
def isolate_records(tmp_path, monkeypatch):
    """读写两侧都改指向 tmp：agent_core 写、main 读，漏一个就还是会碰真文件。"""
    fake = str(tmp_path / "records.jsonl")
    size_before = os.path.getsize(REAL_RECORDS) if os.path.exists(REAL_RECORDS) else 0

    import agent_core
    monkeypatch.setattr(agent_core, "RECORDS_PATH", fake)
    try:
        import main
        monkeypatch.setattr(main, "RECORDS_PATH", fake)
    except Exception:
        pass

    yield fake

    size_after = os.path.getsize(REAL_RECORDS) if os.path.exists(REAL_RECORDS) else 0
    assert size_after == size_before, "测试写到了真实 records.jsonl"
