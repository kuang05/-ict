# -*- coding: utf-8 -*-
"""复诊时序对比 · 单元测试（纯逻辑，无模型无网络）"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import followup as fu


def _f(dark=10.0, rust=2.0, mildew=1.0, yellow=3.0):
    return {"dark_pct": dark, "rust_pct": rust, "mildew_pct": mildew,
            "yellow_pct": yellow, "leaf_pct": 90.0, "cluster": 0.1}


def test_improved():
    c = fu.compare(_f(), _f(dark=2.0))
    assert c["verdict"] == "improved" and c["change_pct"] < -20
    assert "有效" in c["advice"]


def test_worsened():
    c = fu.compare(_f(), _f(dark=30.0))
    assert c["verdict"] == "worsened" and c["change_pct"] > 20
    assert "植保站" in c["advice"]


def test_stable():
    c = fu.compare(_f(), _f(dark=10.5))
    assert c["verdict"] == "stable"
    assert "无明显变化" in c["advice"]


def test_class_changed_overrides():
    a = {"top": {"class_id": "Tomato___Late_blight"}}
    b = {"top": {"class_id": "Tomato___Early_blight"}}
    c = fu.compare(_f(), _f(dark=2.0), a, b)
    assert c["class_changed"] is True
    assert "两次识别结果不同" in c["advice"]


def test_zero_signal_edge():
    c = fu.compare(_f(0, 0, 0, 0), _f(0, 0, 0, 0))
    assert c["verdict"] == "stable"
