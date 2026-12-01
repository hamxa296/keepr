"use client";

import { useEffect, useRef, useState } from "react";
import type { FaceDetector } from "@mediapipe/tasks-vision";
import { PageShell } from "@/components/page-shell";
import { decode, isImage } from "@/lib/images";

const LOCAL_MODEL = "/models/blaze_face_short_range.tflite";
const REMOTE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const MAX_SIDE = 1024; // drawn preview size; detection runs on the same downscaled bitmap

type Item = { name: string; faces: number; ms: number; dataUrl: string };
type Box = { x: number; y: number; w: number; h: number; score: number };

// BlazeFace sees the photo squashed to 128x128 px, so a face that is 5% of a group shot ends up
// a few pixels wide and is missed. We also run it on overlapping zoomed-in tiles (half and a
// quarter of the short side), map the boxes back, and merge duplicates.
const TILE_FRACTIONS = [1 / 2, 1 / 4];
const TILE_OVERLAP = 0.25;
// A zoomed-in tile of plain texture (curtain, wall, shirt) can fool BlazeFace at 50-66%, so tile
// hits need a higher score than whole-photo hits. Real faces in tiles usually score above this.
const TILE_MIN_SCORE = 0.8;

function overlap(a: Box, b: Box) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  // intersection over the smaller box, so a face cut by a tile edge merges with the whole face
  return inter / Math.max(1, Math.min(a.w * a.h, b.w * b.h));
}

function mergeBoxes(boxes: Box[]) {
  const kept: Box[] = [];
  for (const b of [...boxes].sort((p, q) => q.score - p.score)) {
    if (kept.every((k) => overlap(k, b) < 0.5)) kept.push(b);
  }
  return kept;
}

function tiles(w: number, h: number) {
  const out: { x: number; y: number; s: number }[] = [];
  for (const f of TILE_FRACTIONS) {
    const s = Math.round(Math.min(w, h) * f);
    const step = Math.round(s * (1 - TILE_OVERLAP));
    const xs = [];
    for (let x = 0; x + s < w; x += step) xs.push(x);
    xs.push(w - s);
    const ys = [];
    for (let y = 0; y + s < h; y += step) ys.push(y);
    ys.push(h - s);
    for (const y of ys) for (const x of xs) out.push({ x, y, s });
  }
  return out;
}

async function detectTiled(det: FaceDetector, img: ImageBitmap): Promise<Box[]> {
  const boxes: Box[] = [];
  const collect = (src: ImageBitmap, ox: number, oy: number, k: number, minScore = 0) => {
    for (const d of det.detect(src).detections) {
      const b = d.boundingBox;
      if (!b || (d.categories[0]?.score ?? 0) < minScore) continue;
      boxes.push({ x: ox + b.originX * k, y: oy + b.originY * k, w: b.width * k, h: b.height * k, score: d.categories[0]?.score ?? 0 });
    }
  };
  collect(img, 0, 0, 1);
  for (const t of tiles(img.width, img.height)) {
    const crop = await createImageBitmap(img, t.x, t.y, t.s, t.s);
    collect(crop, t.x, t.y, 1, TILE_MIN_SCORE);
    crop.close();
  }
  return mergeBoxes(boxes);
}

export default function Faces() {
  const detector = useRef<FaceDetector | null>(null);
  const [status, setStatus] = useState("Loading MediaPipe face detector…");
  const [ready, setReady] = useState(false);
  const [items, setItems] = useState<Item[]>([]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { FaceDetector, FilesetResolver } = await import("@mediapipe/tasks-vision");
        const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
        const local = await fetch(LOCAL_MODEL, { method: "HEAD" });
        detector.current = await FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: local.ok ? LOCAL_MODEL : REMOTE_MODEL },
          runningMode: "IMAGE",
          minDetectionConfidence: 0.5,
        });
        if (cancelled) return;
        setStatus("Ready. Pick about 20 of your own photos.");
        setReady(true);
      } catch (e) {
        if (!cancelled) setStatus(`Could not start the detector: ${e instanceof Error ? e.message : e}`);
      }
    })();
    return () => {
      cancelled = true;
      detector.current?.close();
    };
  }, []);

  async function detectAll(files: FileList | null) {
    if (!files || !detector.current) return;
    const list = Array.from(files).filter(isImage);
    const out: Item[] = [];
    for (const [n, file] of list.entries()) {
      setStatus(`Detecting ${n + 1} of ${list.length}…`);
      const full = await decode(file);
      const scale = Math.min(1, MAX_SIDE / Math.max(full.width, full.height));
      const bmp = await createImageBitmap(full, {
        resizeWidth: Math.round(full.width * scale),
        resizeHeight: Math.round(full.height * scale),
        resizeQuality: "high",
      });

      // Detect on the full-resolution photo (tiles keep detail), then scale boxes to the preview.
      const t0 = performance.now();
      const detections = (await detectTiled(detector.current, full)).map((b) => ({
        x: b.x * scale,
        y: b.y * scale,
        w: b.w * scale,
        h: b.h * scale,
        score: b.score,
      }));
      const ms = performance.now() - t0;
      full.close();

      const canvas = document.createElement("canvas");
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(bmp, 0, 0);
      const stroke = Math.max(2, Math.round(bmp.width / 300));
      ctx.lineWidth = stroke;
      ctx.font = `${stroke * 6}px system-ui, sans-serif`;
      for (const b of detections) {
        ctx.strokeStyle = "#f97316";
        ctx.strokeRect(b.x, b.y, b.w, b.h);
        const label = `${Math.round(b.score * 100)}%`;
        const tw = ctx.measureText(label).width + stroke * 4;
        ctx.fillStyle = "#f97316";
        ctx.fillRect(b.x - stroke / 2, b.y - stroke * 8, tw, stroke * 8);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, b.x + stroke * 1.5, b.y - stroke * 2);
      }
      bmp.close();
      out.push({ name: file.name, faces: detections.length, ms, dataUrl: canvas.toDataURL("image/jpeg", 0.85) });
      setItems([...out]);
    }
    const total = out.reduce((s, i) => s + i.faces, 0);
    const avg = out.reduce((s, i) => s + i.ms, 0) / Math.max(1, out.length);
    setStatus(`${out.length} photos, ${total} ${total === 1 ? "face" : "faces"}, ${avg.toFixed(1)} ms per photo on average.`);
  }

  return (
    <PageShell
      title="Face boxes"
      lede="MediaPipe Tasks Vision face detection (BlazeFace short range) on your own photos, with a box drawn on every face."
      status={status}
    >
      <input
        type="file"
        accept="image/*"
        multiple
        disabled={!ready}
        onChange={(e) => detectAll(e.target.files)}
        className="file-input"
      />
      <ul className="mt-8 grid items-start gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {items.map((it) => (
          <li key={it.dataUrl} className="card overflow-hidden">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={it.dataUrl} alt={it.name} className="w-full" />
            <div className="flex justify-between p-3 text-xs text-muted">
              <span className="truncate">{it.name}</span>
              <span className="shrink-0 tabular-nums">
                {it.faces} {it.faces === 1 ? "face" : "faces"} · {it.ms.toFixed(0)} ms
              </span>
            </div>
          </li>
        ))}
      </ul>
    </PageShell>
  );
}
