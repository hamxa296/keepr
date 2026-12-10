"""Fetch the face-recognition model used to split bursts by person (decisions.md D34) and store it
INT8 (weights only) at app/public/models/face_embed.onnx (~3.5 MB; git-ignored like every .onnx).

Model: InsightFace MobileFaceNet w600k_mbf (ArcFace loss, WebFace600K), from the buffalo_s pack.
Licence: InsightFace pretrained models are for non-commercial research use only, which covers this
course project and the paper demo; do not ship it in a commercial product.

Run once from the repo root (needs numpy, onnx, onnxruntime):
    python app/scripts/get_face_model.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
MEMBER = "w600k_mbf.onnx"
OUT = Path(__file__).resolve().parents[1] / "public" / "models" / "face_embed.onnx"


def quantize_weights_only(m):
    """Like src/keepr/export.py: int8 Conv/Gemm weights + a per-channel scale; maths stays FP32. The
    model is opset 11, where DequantizeLinear has no axis, so the weight is rebuilt as Cast * scale."""
    from onnx import helper, numpy_helper
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    new_nodes, done = [], set()
    for node in g.node:
        if node.op_type in ("Conv", "Gemm") and len(node.input) > 1 and node.input[1] in inits:
            name = node.input[1]
            if name in done:
                continue
            w = numpy_helper.to_array(inits[name]).astype(np.float32)
            axis = 0 if node.op_type == "Conv" else (0 if any(a.name == "transB" and a.i for a in node.attribute) else 1)
            red = tuple(i for i in range(w.ndim) if i != axis)
            scale = np.maximum(np.abs(w).max(axis=red), 1e-12) / 127.0
            shp = [1] * w.ndim
            shp[axis] = -1
            q = np.clip(np.round(w / scale.reshape(shp)), -127, 127).astype(np.int8)
            g.initializer.remove(inits[name])
            g.initializer.extend([numpy_helper.from_array(q, name + "_q"),
                                  numpy_helper.from_array(scale.reshape(shp).astype(np.float32), name + "_scale")])
            new_nodes.append(helper.make_node("Cast", [name + "_q"], [name + "_f"], to=1, name=name + "_cast"))
            new_nodes.append(helper.make_node("Mul", [name + "_f", name + "_scale"], [name], name=name + "_dq"))
            done.add(name)
    nodes = new_nodes + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    return m


def main():
    import onnx
    import onnxruntime as ort
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if src and src.suffix == ".onnx":
        raw = src.read_bytes()
    else:
        data = src.read_bytes() if src else urllib.request.urlopen(URL).read()
        raw = zipfile.ZipFile(io.BytesIO(data)).read(MEMBER)
    q = quantize_weights_only(onnx.load_from_string(raw))
    onnx.checker.check_model(q)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(q, str(OUT))
    # parity: cosine between FP32 and INT8 embeddings on random face-sized inputs
    x = np.random.default_rng(0).uniform(-1, 1, (8, 3, 112, 112)).astype(np.float32)
    a, b = (ort.InferenceSession(s, providers=["CPUExecutionProvider"]) for s in (raw, str(OUT)))
    ea = np.concatenate([a.run(None, {a.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(8)])
    eb = np.concatenate([b.run(None, {b.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(8)])
    cos = (ea * eb).sum(1) / np.linalg.norm(ea, axis=1) / np.linalg.norm(eb, axis=1)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB); FP32 vs INT8 embedding cosine min {cos.min():.4f}")


if __name__ == "__main__":
    main()
