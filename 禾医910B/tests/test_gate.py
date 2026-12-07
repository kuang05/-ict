import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

import pytest

# 门控权重与演示图不入库(gitignored)：无资产时跳过，云端有资产则完整跑
torch = pytest.importorskip("torch")
_CK = os.path.join(ROOT, "model", "checkpoints")
_DEMO = os.path.join(ROOT, "data", "demo_images")
if not (os.path.isdir(_DEMO) and os.path.exists(os.path.join(_CK, "corn_gate.pt"))
        and os.path.exists(os.path.join(_CK, "best_v3_hr.pth"))):
    pytest.skip("玉米门权重/演示图未随仓(gitignored)，跳过门控用例", allow_module_level=True)

@pytest.fixture(scope="module")
def healthy_corn():
    p = os.path.join(ROOT, "data", "demo_images", "Corn___healthy_field_sample.jpg")
    return open(p, "rb").read()

@pytest.fixture(scope="module")
def diseased_corn():
    p = os.path.join(ROOT, "data", "demo_images", "Corn_(maize)___Common_rust_", "sample1.jpg")
    return open(p, "rb").read()

def test_gate_healthy(healthy_corn):
    import vision
    g = vision.corn_gate(healthy_corn)
    assert g["healthy"] is True and g["confidence"] >= 0.9

def test_gate_diseased(diseased_corn):
    import vision
    g = vision.corn_gate(diseased_corn)
    assert g["healthy"] is False

def test_image_diagnose_healthy_path(healthy_corn):
    import agent_core
    r = agent_core.image_diagnose(image_bytes=healthy_corn)
    assert r["verdict"] == "healthy"
    assert r["top"]["class_id"] == "Corn___healthy"
    assert r["top"]["kb_source"] == "KB:Corn___healthy"

def test_image_diagnose_diseased_path(diseased_corn):
    import agent_core
    r = agent_core.image_diagnose(image_bytes=diseased_corn)
    assert r["verdict"] in ("disease", "unclear")   # 锈病样例应为disease
    assert r["predictions"][0]["class_id"].startswith("Corn___")

def test_image_diagnose_gradcam(diseased_corn):
    import agent_core
    r = agent_core.image_diagnose(image_bytes=diseased_corn, with_gradcam=True)
    assert len(r["heatmap_png_b64"]) > 1000
