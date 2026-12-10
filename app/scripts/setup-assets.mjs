// Copies the onnxruntime-web and MediaPipe wasm runtimes into public/ so they are served
// from our own origin at the exact installed versions, and downloads the MediaPipe face
// detector model. Runs automatically after `npm install` (postinstall).
import { cpSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const pub = join(root, "public");

function copyDir(from, to, filter) {
  mkdirSync(to, { recursive: true });
  cpSync(from, to, { recursive: true, filter });
}

copyDir(join(root, "node_modules/onnxruntime-web/dist"), join(pub, "ort"), (src) =>
  !src.includes(".") || /ort-wasm-[^/]*\.(wasm|mjs)$/.test(src),
);
copyDir(join(root, "node_modules/@mediapipe/tasks-vision/wasm"), join(pub, "mediapipe"));

const MODELS = [
  // face detector for /faces, face landmarker for the closed-eye check on the main page
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];
for (const url of MODELS) {
  const out = join(pub, "models", url.split("/").pop());
  if (existsSync(out)) continue;
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, Buffer.from(await res.arrayBuffer()));
    console.log("downloaded", out);
  } catch (e) {
    console.warn(`Could not download ${url} (${e.message}); the app will fetch it from Google at runtime.`);
  }
}
if (!existsSync(join(pub, "models", "face_embed.onnx")))
  console.warn("No public/models/face_embed.onnx: bursts won't split by person (D34). Run: python app/scripts/get_face_model.py");
console.log("assets ready in public/ort, public/mediapipe, public/models");
