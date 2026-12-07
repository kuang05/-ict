# -*- coding: utf-8 -*-
"""OrangePi AIpro (Ascend310B4) 端侧推理脚本 —— 配合 model/deploy/best_v3_Ascend310B4.om

依赖（板子上）: pip install acl  (随 CANN Toolkit 自带 pyACL) + pillow + numpy
用法: python infer_om.py --om best_v3_Ascend310B4.om --image leaf.jpg

说明: 这是 acl 标准五步流的最小可读实现（init → load → 传输入 → 执行 → 反初始化），
预处理与 eval_v3 完全一致（Resize 1.15x → CenterCrop 224 → ImageNet 归一化），
保证端侧输出与云端评测同一口径。
"""
import argparse
import numpy as np
from PIL import Image

classes_default = None  # 部署时随 om 附带 classes27.json


def preprocess(path):
    """与云端 eval_v3.make_tf 完全一致的预处理。"""
    img = Image.open(path).convert("RGB")
    import torchvision.transforms as T
    tf = T.Compose([
        T.Resize(int(224 * 1.15)), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return tf(img).unsqueeze(0).numpy().astype(np.float32)  # 1,3,224,224


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", default="best_v3_Ascend310B4.om")
    ap.add_argument("--image", required=True)
    ap.add_argument("--classes", default="classes27.json")
    args = ap.parse_args()

    import acl  # pyACL（板子随 CANN 提供）
    ret = acl.init()
    assert ret == 0, f"acl.init failed: {ret}"
    ret = acl.rt.set_device(0)
    acl.rt.create_context(0)
    stream, _ = acl.rt.create_stream()

    # 加载离线模型
    model_desc = acl.mdl.load_from_file(args.om)
    model = acl.mdl.create_desc()
    acl.mdl.get_desc(model, model_desc)

    host_in, _ = acl.util.npy_to_tensor(preprocess(args.image))
    dev_in = acl.rt.malloc(host_in.size, 0)
    acl.rt.memcpy(dev_in, host_in.size, host_in, host_in.size, 1)
    ds = acl.mdl.create_dataset()
    data = acl.create_data_buffer(dev_in, host_in.size)
    acl.mdl.add_dataset_buffer(ds, 0, data)

    ret = acl.mdl.execute(model, ds)
    assert ret == 0, f"execute failed: {ret}"

    out_buf = acl.mdl.get_dataset_buffer(ds, 0)
    out_host, _ = acl.util.tensor_to_npy(out_buf)
    logits = np.frombuffer(out_host.tobytes(), dtype=np.float32)
    probs = softmax(logits)

    classes = json_load(args.classes) if args.classes and os.path.exists(args.classes) else None
    top = probs.argsort()[::-1][:3]
    for i in top:
        name = classes[i] if classes else f"class_{i}"
        print(f"{name:44s} {probs[i]*100:5.1f}%")

    # 反初始化
    acl.mdl.unload(model_desc)
    acl.destroy_data_buffer(ds)
    acl.rt.free(dev_in)
    acl.rt.destroy_stream(stream)
    acl.rt.destroy_context()
    acl.rt.reset_device(0)
    acl.finalize()


def json_load(p):
    import json
    with open(p, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()
