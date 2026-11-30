// onnxruntime-web loader. The wasm runtime is served from /ort/ (copied there by
// scripts/setup-assets.mjs) so it always matches the installed package version.
import type { InferenceSession } from "onnxruntime-web";

export type Backend = "wasm" | "webgpu";

export const DEFAULT_MODEL = "/models/mobilenet_v3_small.onnx";

let ortPromise: Promise<typeof import("onnxruntime-web")> | null = null;

export function loadOrt() {
  ortPromise ??= import("onnxruntime-web").then((ort) => {
    ort.env.wasm.wasmPaths = "/ort/";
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
      `Could not load ${modelUrl} (HTTP ${res.status}). Run \`python scripts/export_mobilenet.py\` from the repo root first.`,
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

export async function loadLabels(): Promise<string[]> {
  const res = await fetch("/models/imagenet_labels.json");
  return res.ok ? res.json() : [];
}
