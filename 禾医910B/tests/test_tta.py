# -*- coding: utf-8 -*-
"""TTA 正确性回归测试。

为什么要单独测：2026-10-30 发现交付路径有两个难发现的口径错误
（docs/11 §26），差值都不大（0.22pp / 0.45pp），靠"看总数"几乎发现不了：

  1. 交付路径根本没开 TTA（单视图 72.79% vs 四视图 73.01%）；
  2. 聚合写成"平均 logits 再 softmax"，而正确做法是"逐视图 softmax 后平均概率"。

这两个错误都不影响实验脚本（实验脚本本来就对），只影响交付代码，
所以必须用**直接断言聚合数学**的单元测试守住，而不是靠跑 benchmark。

本文件不依赖权重（用假的 net / 随机图），因此在任何环境都能跑。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

import pytest

torch = pytest.importorskip("torch")
PIL_Image = pytest.importorskip("PIL.Image")


def test_mean_of_softmax_not_equal_softmax_of_mean():
    """把踩过的坑写成断言：两者数学上不等，差值可与真实增益同量级。"""
    torch.manual_seed(0)
    logits = torch.randn(4, 27) * 3.0
    a = torch.softmax(logits, 1).mean(0)
    b = torch.softmax(logits.mean(0), 0)
    assert not torch.allclose(a, b, atol=1e-6), \
        "若这一条失败，说明 torch 的 softmax 语义变了，TTA 聚合需重新推导"
    # 差值在实际 logits 尺度下可达 0.01 以上（足以翻 1~2 张的 argmax）
    assert float((a - b).abs().max()) > 1e-3


def test_tta_views_shape_and_flip_semantics():
    """4 视图：224/288 × {不翻, 翻}；翻转必须在 crop 之后，且是真镜像。"""
    import vision
    img = PIL_Image.new("RGB", (320, 240), color=(120, 60, 30))
    eng_cls = vision.VisionEngine
    # 借用实例方法但不需要完整引擎：直接调未绑定的函数
    views = eng_cls._tta_views(object.__new__(eng_cls), img)
    assert len(views) == 4
    shapes = [tuple(v.shape) for v in views]
    assert shapes[0] == (1, 3, 224, 224)
    assert shapes[2] == (1, 3, 288, 288)
    # 224 与 224-flip 应互为水平镜像
    assert torch.allclose(views[1], torch.flip(views[0], dims=[3]), atol=1e-6)


def test_tta_flag_defaults_by_quality(monkeypatch):
    """best 档默认开 TTA；fast/balanced 默认关（保延迟）。"""
    import importlib

    import vision
    for q, expect in (("best", True), ("balanced", False), ("fast", False)):
        monkeypatch.setenv("HEYI_QUALITY", q)
        monkeypatch.delenv("HEYI_TTA", raising=False)
        m = importlib.reload(vision)
        assert m.TTA_ON is expect, "%s 档 TTA 默认值应为 %s" % (q, expect)
    # 显式覆盖优先
    monkeypatch.setenv("HEYI_TTA", "1")
    monkeypatch.setenv("HEYI_QUALITY", "balanced")
    m = importlib.reload(vision)
    assert m.TTA_ON is True
    monkeypatch.setenv("HEYI_TTA", "0")
    monkeypatch.setenv("HEYI_QUALITY", "best")
    m = importlib.reload(vision)
    assert m.TTA_ON is False
