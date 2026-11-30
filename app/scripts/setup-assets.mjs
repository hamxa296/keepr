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

const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const faceOut = join(pub, "models", "blaze_face_short_range.tflite");
if (!existsSync(faceOut)) {
  try {
    const res = await fetch(FACE_MODEL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    mkdirSync(dirname(faceOut), { recursive: true });
    writeFileSync(faceOut, Buffer.from(await res.arrayBuffer()));
    console.log("downloaded", faceOut);
  } catch (e) {
    console.warn(`Could not download the face model (${e.message}); /faces will fetch it from Google at runtime.`);
  }
}
console.log("assets ready in public/ort, public/mediapipe, public/models");
