"""Export a pretrained MobileNet to ONNX for the browser app's "hello world" and speed test.

This is the placeholder model (Feasibility Checklist v2.4, Day 1 and Day 2, role C). It is
swapped for A's real checkpoint on Day 3 (see src/keepr/export.py).

    python scripts/export_mobilenet.py                 # MobileNetV3-Small (default)
    python scripts/export_mobilenet.py --arch mobilenet_v2

Writes, next to the app so `npm run dev` serves them:
    app/public/models/<arch>.onnx         FP32, fixed input 1x3x224x224, opset 17 (not committed)
    app/public/models/imagenet_labels.json 1000 ImageNet class names (not committed)

Input is an ImageNet-normalised NCHW float32 tensor named "input"; output is "logits" (1x1000).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "app" / "public" / "models"

ARCHES = {
    "mobilenet_v3_small": torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
    "mobilenet_v2": torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=sorted(ARCHES), default="mobilenet_v3_small")
    ap.add_argument("--size", type=int, default=224, help="input side in pixels (fixed)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--random-weights",
        action="store_true",
        help="skip the weight download (offline smoke test only; predictions are meaningless)",
    )
    args = ap.parse_args()

    weights = ARCHES[args.arch]
    model = getattr(torchvision.models, args.arch)(weights=None if args.random_weights else weights).eval()
    dummy = torch.randn(1, 3, args.size, args.size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"{args.arch}.onnx"
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    labels_path = args.out_dir / "imagenet_labels.json"
    labels_path.write_text(json.dumps(weights.meta["categories"]) + "\n")

    # Sanity check: ONNX Runtime on CPU must match PyTorch.
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"input": dummy.numpy()})[0]
        with torch.no_grad():
            want = model(dummy).numpy()
        print(f"max |onnx - torch| = {np.abs(got - want).max():.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped the parity check")

    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {labels_path}")


if __name__ == "__main__":
    main()
