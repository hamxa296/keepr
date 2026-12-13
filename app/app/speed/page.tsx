"use client";

import { useState } from "react";
import { PageShell } from "@/components/page-shell";
import { decode, isImage, toTensorData } from "@/lib/images";
import { type Backend, MODELS, SCORER, createSession, hasWebGPU, resizeFor, run } from "@/lib/ort";

const N_PHOTOS = 50;
const WARMUP = 3;

type Stats = {
  backend: Backend;
  model: string;
  n: number;
  loadMs: number;
  meanTotal: number;
  meanInfer: number;
  median: number;
  p95: number;
  threads: number;
};

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const quantile = (xs: number[], q: number) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};

/** Noise images, used when no photos are picked, so the test still runs end to end. */
async function syntheticPhotos(n: number) {
  const out: ImageBitmap[] = [];
  for (let k = 0; k < n; k++) {
    const c = new OffscreenCanvas(1200, 900);
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(1200, 900);
    for (let i = 0; i < img.data.length; i++) img.data[i] = (i * 2654435761 + k * 97) & 255;
    ctx.putImageData(img, 0, 0);
    out.push(await createImageBitmap(c));
  }
  return out;
}

export default function Speed() {
  const [files, setFiles] = useState<File[]>([]);
  const [backend, setBackend] = useState<Backend>("wasm");
  const [model, setModel] = useState(SCORER.url);
  const [status, setStatus] = useState(
    `Pick ${N_PHOTOS} photos (or run on ${N_PHOTOS} synthetic images), then choose a model.`,
  );
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<Stats[]>([]);

  async function start() {
    setRunning(true);
    try {
      setStatus("Loading model…");
      const t0 = performance.now();
      const session = await createSession(model, backend);
      const resize = resizeFor(model);
      const loadMs = performance.now() - t0;

      setStatus("Decoding photos…");
      const bitmaps = files.length
        ? await Promise.all(files.slice(0, N_PHOTOS).map((f) => decode(f)))
        : await syntheticPhotos(N_PHOTOS);

      for (let i = 0; i < WARMUP; i++) await run(session, toTensorData(bitmaps[i % bitmaps.length], 224, resize));

      const total: number[] = [];
      const infer: number[] = [];
      for (const [i, bmp] of bitmaps.entries()) {
        setStatus(`Timing photo ${i + 1} of ${bitmaps.length}…`);
        const a = performance.now();
        const data = toTensorData(bmp, 224, resize);
        const b = performance.now();
        await run(session, data);
        const c = performance.now();
        total.push(c - a);
        infer.push(c - b);
      }
      bitmaps.forEach((b) => b.close());
      await session.release();

      const { loadOrt } = await import("@/lib/ort");
      const ort = await loadOrt();
      const s: Stats = {
        backend,
        model: model.split("/").pop() ?? model,
        n: total.length,
        loadMs,
        meanTotal: mean(total),
        meanInfer: mean(infer),
        median: quantile(total, 0.5),
        p95: quantile(total, 0.95),
        threads: backend === "wasm" ? (ort.env.wasm.numThreads as number) : 0,
      };
      setHistory((h) => [s, ...h]);
      setStatus(`${s.meanTotal.toFixed(1)} ms per photo on average over ${s.n} photos (${backend}).`);
    } catch (e) {
      setStatus(String(e instanceof Error ? e.message : e));
    } finally {
      setRunning(false);
    }
  }

  const row = (s: Stats) =>
    [s.model, s.backend, s.n, s.meanTotal.toFixed(1), s.meanInfer.toFixed(1), s.median.toFixed(1), s.p95.toFixed(1)].join("\t");

  return (
    <PageShell
      title="Browser speed test"
      lede={`Average milliseconds per photo over ${N_PHOTOS} photos, including resize and normalisation. ${WARMUP} warm-up runs are not counted. Target from the checklist: under 100 ms.`}
      status={status}
    >
      <div className="flex flex-wrap items-end gap-4">
        <label className="flex flex-col gap-1 text-sm">
          Photos
          <input
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            disabled={running}
            onChange={(e) => setFiles(Array.from(e.target.files ?? []).filter(isImage))}
            className="file-input"
          />
        </label>
        <label className="flex flex-col gap-1 text-sm">
          Backend
          <select
            value={backend}
            disabled={running}
            onChange={(e) => setBackend(e.target.value as Backend)}
            className="field"
          >
            <option value="wasm">wasm (CPU)</option>
            <option value="webgpu" disabled={!hasWebGPU()}>
              webgpu{hasWebGPU() ? "" : " (not available)"}
            </option>
          </select>
        </label>
        <label className="flex min-w-64 flex-1 flex-col gap-1 text-sm">
          Model (pick one or type a URL)
          <input
            value={model}
            list="models"
            disabled={running}
            onChange={(e) => setModel(e.target.value)}
            className="field"
          />
          <datalist id="models">
            {MODELS.map((m) => (
              <option key={m.url} value={m.url}>
                {m.label}
              </option>
            ))}
          </datalist>
        </label>
        <button onClick={start} disabled={running} className="btn">
          {running ? "Running…" : files.length ? `Run on ${Math.min(files.length, N_PHOTOS)} photos` : "Run on synthetic images"}
        </button>
      </div>
      {files.length > 0 && files.length < N_PHOTOS && (
        <p className="mt-3 text-sm text-muted">
          {files.length} photos picked. The checklist asks for {N_PHOTOS}.
        </p>
      )}

      {history.length > 0 && (
        <div className="mt-8 overflow-x-auto">
          <table className="w-full text-left text-sm tabular-nums" id="results">
            <thead className="text-muted">
              <tr>
                <th className="py-2 pr-4 font-medium">Model</th>
                <th className="py-2 pr-4 font-medium">Backend</th>
                <th className="py-2 pr-4 font-medium">Photos</th>
                <th className="py-2 pr-4 font-medium">Mean ms/photo</th>
                <th className="py-2 pr-4 font-medium">Inference only</th>
                <th className="py-2 pr-4 font-medium">Median</th>
                <th className="py-2 pr-4 font-medium">p95</th>
                <th className="py-2 pr-4 font-medium">Load ms</th>
                <th className="py-2 font-medium" />
              </tr>
            </thead>
            <tbody>
              {history.map((s, i) => (
                <tr key={i} className="border-t border-line">
                  <td className="py-2 pr-4">{s.model}</td>
                  <td className="py-2 pr-4">
                    {s.backend}
                    {s.threads ? ` ×${s.threads}` : ""}
                  </td>
                  <td className="py-2 pr-4">{s.n}</td>
                  <td className="py-2 pr-4 font-semibold">{s.meanTotal.toFixed(1)}</td>
                  <td className="py-2 pr-4">{s.meanInfer.toFixed(1)}</td>
                  <td className="py-2 pr-4">{s.median.toFixed(1)}</td>
                  <td className="py-2 pr-4">{s.p95.toFixed(1)}</td>
                  <td className="py-2 pr-4">{s.loadMs.toFixed(0)}</td>
                  <td className="py-2">
                    <button className="text-accent underline-offset-2 hover:underline" onClick={() => navigator.clipboard.writeText(row(s))}>
                      Copy
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </PageShell>
  );
}
