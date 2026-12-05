// onnxruntime-web loader. The wasm runtime is served from /ort/ (copied there by
// scripts/setup-assets.mjs) so it always matches the installed package version.
import type { InferenceSession } from "onnxruntime-web";

export type Backend = "wasm" | "webgpu";

export const DEFAULT_MODEL = "/models/mobilenet_v3_small.onnx";

/** Models the demo pages can pick. `resize` is the short side before the centre crop: the
 * placeholder uses the ImageNet recipe (256 then 224); our scorer was trained and evaluated with
 * Resize(224) + CenterCrop(224) (src/keepr/data.py), so it must get exactly that. */
export type ModelOption = { url: string; label: string; resize: number };

export const MODELS: ModelOption[] = [
  { url: "/models/keepr_scorer_int8_weights.onnx", label: "Keepr scorer, INT8 weights", resize: 224 },
  { url: "/models/keepr_scorer_int8_static_minmax.onnx", label: "Keepr scorer, INT8 static (minmax)", resize: 224 },
  { url: "/models/keepr_scorer_int8_static_percentile.onnx", label: "Keepr scorer, INT8 static (percentile)", resize: 224 },
  { url: "/models/keepr_scorer_fp32.onnx", label: "Keepr scorer, FP32", resize: 224 },
  { url: "/models/keepr_scorer_int8_dynamic.onnx", label: "Keepr scorer, INT8 dynamic", resize: 224 },
  { url: DEFAULT_MODEL, label: "Placeholder MobileNetV3-Small", resize: 256 },
];

/** The scorer the app uses for ranking (chosen in decisions.md D12). */
export const SCORER = MODELS[0];

export const resizeFor = (url: string) => MODELS.find((m) => m.url === url)?.resize ?? 256;

/** Preprocessing and temperature written next to the models by `python -m keepr.export`. */
export type ScorerMeta = {
  run: string;
  size: number;
  resize: number;
  temperature: number | null;
  /** normalisation the model was trained with (ImageNet for EfficientNet, others for CLIP-style students) */
  mean?: number[];
  std?: number[];
  files?: Record<string, string>;
};

/** The variant the app ships (D12). To swap in a new model, re-run `python -m keepr.export --ckpt <best.pt>`:
 * it rewrites keepr_scorer.json, and the app picks up the file named there with no code change. */
export const SHIPPED_VARIANT = "int8_weights";

/** URL of the shipped scorer: the file keepr_scorer.json names, else the default name. */
export function shippedModelUrl(meta: ScorerMeta | null) {
  const f = meta?.files?.[SHIPPED_VARIANT];
  return f ? `/models/${f}` : SCORER.url;
}

export async function loadScorerMeta(): Promise<ScorerMeta | null> {
  const res = await fetch("/models/keepr_scorer.json");
  return res.ok ? res.json() : null;
}

let ortPromise: Promise<typeof import("onnxruntime-web")> | null = null;
let wantProxy = false;

/** Call before the first session is created: runs onnxruntime in its own worker, so the page stays
 * responsive while a whole camera roll is scored. The speed test leaves it off (no message passing). */
export function enableOrtProxy() {
  wantProxy = true;
}

export function loadOrt() {
  ortPromise ??= import("onnxruntime-web").then((ort) => {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.proxy = wantProxy;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    return ort;
  });
  return ortPromise;
}

export function hasWebGPU() {
  return typeof navigator !== "undefined" && "gpu" in navigator;
}

export async function createSession(modelUrl: string, backend: Backend): Promise<InferenceSession> {
  const ort = await loadOrt();
  const res = await fetch(modelUrl);
  if (!res.ok) {
    throw new Error(
      `Could not load ${modelUrl} (HTTP ${res.status}). Run \`python -m keepr.export\` (Keepr scorer) or \`python scripts/export_mobilenet.py\` (placeholder) from the repo root first.`,
    );
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  return ort.InferenceSession.create(bytes, { executionProviders: [backend], graphOptimizationLevel: "all" });
}

export async function run(session: InferenceSession, data: Float32Array, size = 224) {
  const ort = await loadOrt();
  const input = new ort.Tensor("float32", data, [1, 3, size, size]);
  const out = await session.run({ [session.inputNames[0]]: input });
  return out[session.outputNames[0]].data as Float32Array;
}

/** Runs the scorer once and returns its score and, when the model has it, the `embed` output
 * (L2-normalised pooled features, used for burst grouping). Older exports have no `embed`. */
export async function runScorer(session: InferenceSession, data: Float32Array, size = 224) {
  const ort = await loadOrt();
  const input = new ort.Tensor("float32", data, [1, 3, size, size]);
  const out = await session.run({ [session.inputNames[0]]: input });
  const score = (out[session.outputNames[0]].data as Float32Array)[0];
  const embed = session.outputNames.includes("embed") ? Float32Array.from(out.embed.data as Float32Array) : null;
  return { score, embed };
}

export async function loadLabels(): Promise<string[]> {
  const res = await fetch("/models/imagenet_labels.json");
  return res.ok ? res.json() : [];
}
