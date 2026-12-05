"""ONNX FP32 and INT8 export of the per-photo scorer s(x) for the browser app (decisions.md D12).

The app scores every photo once and compares scores (P(A preferred) = sigmoid((sA - sB) / T)),
so only the Scorer is exported, not the Siamese wrapper.

Export only (no data needed; FP32 + dynamic INT8):
    python -m keepr.export --ckpt results/baseline_effb0/20261129_effb0_s0/best.pt

Full run on Kaggle (CPU session is enough): adds static INT8, calibrated on train-split photos,
and scores every variant on the test pairs so the accuracy drop is measured, not guessed:
    python -m keepr.make_pairs --root $DATA && \
    python -m keepr.export --ckpt results/baseline_effb0/20261129_effb0_s0/best.pt \
        --pairs data/processed/pairs.csv --image-root $DATA --out /kaggle/working/export

Writes to --out (default app/public/models, served by `npm run dev`):
    keepr_scorer_fp32.onnx         FP32, input "input" [N,3,224,224], outputs "score" [N] and
                                   "embed" [N,1280] (L2-normalised pooled features, for burst grouping)
    keepr_scorer_int8_weights.onnx INT8 weights only (stored small, computed in FP32)
    keepr_scorer_int8_dynamic.onnx INT8 weights, activations quantised at run time
    keepr_scorer_int8_static_<m>.onnx INT8 weights + activations (QDQ, per-channel), if --pairs given
    keepr_scorer.json              preprocessing, temperature T and file list, read by the app
    export_metrics.json            sizes, parity vs PyTorch and test-pair accuracy per variant
    preds/<run>_<variant>_test.csv preds contract, so `python -m keepr.evaluate` works on them
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from keepr.data import build_transform, load_pairs, norm_stats
from keepr.models import Scorer

ROOT = Path(__file__).resolve().parents[2]
OPSET = 17


def load_scorer(ckpt_path: str) -> tuple[Scorer, dict, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    m = cfg.get("model", {})
    scorer = Scorer(m.get("backbone", "efficientnet_b0"), pretrained=False, dropout=m.get("dropout", 0.2))
    state = {k.removeprefix("scorer."): v for k, v in ck["model"].items()}
    scorer.load_state_dict(state)
    return scorer.eval(), cfg, ck


class ScoreAndEmbed(torch.nn.Module):
    """Scorer with a second output: the pooled backbone features (the head's input), L2-normalised.
    The app groups photos into bursts by cosine similarity of `embed`, so grouping costs no extra pass
    and no second model. `score` stays output 0, so code that reads only the first output is unchanged."""

    def __init__(self, scorer: Scorer):
        super().__init__()
        self.scorer = scorer

    def forward(self, x: torch.Tensor):
        f = self.scorer.backbone(x)
        return self.scorer.head(f).squeeze(-1), torch.nn.functional.normalize(f, dim=-1)


def export_fp32(scorer: Scorer, path: Path, size: int) -> None:
    dummy = torch.randn(2, 3, size, size)
    torch.onnx.export(ScoreAndEmbed(scorer).eval(), (dummy,), str(path), input_names=["input"],
                      output_names=["score", "embed"],
                      dynamic_axes={"input": {0: "n"}, "score": {0: "n"}, "embed": {0: "n"}},
                      opset_version=OPSET, dynamo=False)


def ort_session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class ImageScorer:
    """Scores image files once each, with the same eval transform the training script used."""

    def __init__(self, image_root: str, size: int, norm: str = "imagenet"):
        self.root, self.tf = image_root, build_transform(size, train=False, norm=norm)

    def tensor(self, rel: str) -> np.ndarray:
        with Image.open(os.path.join(self.root, rel)) as im:
            return self.tf(im.convert("RGB")).numpy()

    def batches(self, rels: list[str], bs: int = 32):
        for i in range(0, len(rels), bs):
            yield rels[i:i + bs], np.stack([self.tensor(r) for r in rels[i:i + bs]])


class CalibReader:
    """onnxruntime CalibrationDataReader over a list of image files, one image per call."""

    def __init__(self, imgs: ImageScorer, rels: list[str]):
        self.it = iter(rels)
        self.imgs = imgs

    def get_next(self):
        rel = next(self.it, None)
        return None if rel is None else {"input": self.imgs.tensor(rel)[None]}

    def rewind(self):  # not needed for a single calibration pass
        pass


def quantize_dynamic(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic as qd
    qd(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True)


def quantize_weights_only(src: Path, dst: Path) -> None:
    """INT8 storage, FP32 maths: each Conv/Gemm weight becomes int8 + a per-output-channel scale behind
    a DequantizeLinear node. The download is ~4x smaller; ONNX Runtime folds the DequantizeLinear at
    load time, so speed matches FP32 and the only error is weight rounding (no activation ranges)."""
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(str(src))
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    new_nodes = []
    done: set[str] = set()
    for node in g.node:
        if node.op_type in ("Conv", "Gemm") and len(node.input) > 1 and node.input[1] in inits:
            name = node.input[1]
            if name not in done:
                w = numpy_helper.to_array(inits[name]).astype(np.float32)
                axis = 0 if node.op_type == "Conv" else (0 if any(a.name == "transB" and a.i for a in node.attribute) else 1)
                red = tuple(i for i in range(w.ndim) if i != axis)
                scale = np.maximum(np.abs(w).max(axis=red), 1e-12) / 127.0
                shp = [1] * w.ndim
                shp[axis] = -1
                q = np.clip(np.round(w / scale.reshape(shp)), -127, 127).astype(np.int8)
                g.initializer.remove(inits[name])
                g.initializer.extend([numpy_helper.from_array(q, name + "_q"),
                                      numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
                                      numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_zp")])
                new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zp"],
                                                  [name], axis=axis, name=name + "_dq"))
                done.add(name)
    nodes = new_nodes + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def quantize_static(src: Path, dst: Path, reader: CalibReader, method: str) -> None:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static as qs
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    qs(str(pre), str(dst), reader, quant_format=QuantFormat.QDQ, per_channel=True,
       activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
       calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                         "entropy": CalibrationMethod.Entropy}[method],
       extra_options={"CalibPercentile": 99.99} if method == "percentile" else None)
    pre.unlink(missing_ok=True)


def parity(scorer: Scorer, path: Path, size: int, x: np.ndarray | None = None) -> dict:
    """Max and mean |score difference| vs PyTorch FP32 on a batch, plus CPU ms per image."""
    if x is None:
        x = np.random.default_rng(0).standard_normal((8, 3, size, size)).astype(np.float32)
    sess = ort_session(path)
    got = sess.run(None, {"input": x})[0]
    with torch.no_grad():
        want = scorer(torch.from_numpy(x)).numpy()
    one = x[:1]
    sess.run(None, {"input": one})
    t0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, {"input": one})
    return {"max_abs_diff": float(np.abs(got - want).max()), "mean_abs_diff": float(np.abs(got - want).mean()),
            "cpu_ms_per_image_batch1": (time.perf_counter() - t0) * 100}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "results/baseline_effb0/20261129_effb0_s0/best.pt"))
    ap.add_argument("--out", type=Path, default=ROOT / "app/public/models")
    ap.add_argument("--pairs", help="pairs.csv; enables static INT8 (train-split calibration) and test eval")
    ap.add_argument("--image-root", help="Phototriage root the pairs.csv paths are relative to")
    ap.add_argument("--n-calib", type=int, default=300, help="train-split photos for static INT8 ranges")
    ap.add_argument("--calib-methods", default="minmax,percentile",
                    help="comma list of static calibration methods to try: minmax, percentile, entropy")
    ap.add_argument("--limit", type=int, default=None, help="score only this many test pairs (smoke test)")
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    scorer, cfg, ck = load_scorer(args.ckpt)
    size = cfg.get("data", {}).get("image_size", 224)
    norm = cfg.get("data", {}).get("norm", "imagenet")  # the app reads mean/std from keepr_scorer.json
    run = cfg.get("run_name", Path(args.ckpt).parent.name)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    files = {"fp32": out / "keepr_scorer_fp32.onnx", "int8_weights": out / "keepr_scorer_int8_weights.onnx",
             "int8_dynamic": out / "keepr_scorer_int8_dynamic.onnx"}
    export_fp32(scorer, files["fp32"], size)
    quantize_weights_only(files["fp32"], files["int8_weights"])
    quantize_dynamic(files["fp32"], files["int8_dynamic"])
    print(f"exported {run} (epoch {ck.get('epoch')}, val acc {ck.get('val_acc', float('nan')):.4f})", flush=True)

    imgs = None
    if args.pairs:
        assert args.image_root, "--image-root is needed with --pairs"
        imgs = ImageScorer(args.image_root, size, norm)
        train = load_pairs(args.pairs, "train")
        pool = sorted(set(train["img_a"]) | set(train["img_b"]))
        rng = np.random.default_rng(0)
        calib = [pool[i] for i in rng.choice(len(pool), size=min(args.n_calib, len(pool)), replace=False)]
        for method in [m.strip() for m in args.calib_methods.split(",") if m.strip()]:
            key = f"int8_static_{method}"
            files[key] = out / f"keepr_scorer_{key}.onnx"
            t0 = time.perf_counter()
            quantize_static(files["fp32"], files[key], CalibReader(imgs, calib), method)
            print(f"{key}: calibrated on {len(calib)} train photos in {time.perf_counter() - t0:.0f} s", flush=True)

    # Parity on real photos when we have them (random noise exaggerates INT8 error).
    x = next(imgs.batches(calib[:8]))[1] if imgs else None
    report = {"run": run, "ckpt": os.path.relpath(args.ckpt, ROOT), "epoch": ck.get("epoch"),
              "val_acc": ck.get("val_acc"), "variants": {}}
    for key, path in files.items():
        report["variants"][key] = {"file": path.name, "mb": round(path.stat().st_size / 1e6, 2),
                                   **parity(scorer, path, size, x)}
        print(key, report["variants"][key], flush=True)

    if imgs:
        test = load_pairs(args.pairs, "test", limit=args.limit)
        rels = sorted(set(test["img_a"]) | set(test["img_b"]))
        print(f"scoring {len(rels)} test photos ({len(test)} pairs) with {len(files) + 1} models", flush=True)
        from keepr.evaluate import metrics
        fns = {"torch_fp32": lambda x: scorer(torch.from_numpy(x)).detach().numpy()}
        for key, path in files.items():
            fns[key] = (lambda s: (lambda x: s.run(None, {"input": x})[0]))(ort_session(path))
        batch = np.concatenate([x for _, x in imgs.batches(rels)])  # decode each photo once (~0.6 GB)
        (out / "preds").mkdir(exist_ok=True)
        ref = None
        with torch.no_grad():
            for key, fn in fns.items():
                t0 = time.perf_counter()
                s = np.concatenate([fn(batch[i:i + 32]) for i in range(0, len(batch), 32)])
                sc = dict(zip(rels, s))
                p = 1 / (1 + np.exp(-(test["img_a"].map(sc) - test["img_b"].map(sc)).to_numpy()))
                df = pd.DataFrame({"pair_id": test["pair_id"], "p_a": p, "label": test["label"],
                                   "vote_frac": test["vote_frac"]})
                df.to_csv(out / "preds" / f"{run}_{key}_test.csv", index=False)
                ref = p if ref is None else ref
                m = metrics(df)
                m["same_choice_as_torch"] = float(((p > 0.5) == (ref > 0.5)).mean())
                m["max_abs_p_diff_vs_torch"] = float(np.abs(p - ref).max())
                m["seconds"] = round(time.perf_counter() - t0, 1)
                report.setdefault("test", {})[key] = m
                print(f"{key:24s} hi-agree acc {m['accuracy_high_agreement']:.4f}  all {m['accuracy_all']:.4f}  "
                      f"ece {m['ece']:.4f}  same choice as torch {m['same_choice_as_torch']:.3f}", flush=True)

    temp = None
    mpath = Path(args.ckpt).parent / "metrics.json"
    if mpath.exists():
        temp = json.loads(mpath.read_text()).get("temperature")
    (out / "keepr_scorer.json").write_text(json.dumps({
        "run": run, "input": "input", "output": "score", "size": size, "resize": size,
        "mean": list(norm_stats(norm)[0]), "std": list(norm_stats(norm)[1]), "temperature": temp,
        "note": "P(A preferred) = sigmoid((score_A - score_B) / temperature). Resize short side to `resize`, centre-crop `size`.",
        "files": {k: v.name for k, v in files.items()},
    }, indent=2) + "\n")
    (out / "export_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}/keepr_scorer.json and export_metrics.json", flush=True)


if __name__ == "__main__":
    main()
