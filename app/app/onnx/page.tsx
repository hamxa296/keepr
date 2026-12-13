"use client";

import { useEffect, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web";
import { PageShell } from "@/components/page-shell";
import { decode, softmax, toTensorData, topK } from "@/lib/images";
import { DEFAULT_MODEL, createSession, loadLabels, run } from "@/lib/ort";

type Result = { name: string; url: string; ms: number; top: { label: string; p: number }[] };

export default function OnnxHelloWorld() {
  const session = useRef<InferenceSession | null>(null);
  const labels = useRef<string[]>([]);
  const [status, setStatus] = useState("Loading model…");
  const [ready, setReady] = useState(false);
  const [results, setResults] = useState<Result[]>([]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        session.current = await createSession(DEFAULT_MODEL, "wasm");
        labels.current = await loadLabels();
        if (cancelled) return;
        setStatus(`Model loaded in ${Math.round(performance.now() - t0)} ms (wasm). Pick a few photos.`);
        setReady(true);
      } catch (e) {
        if (!cancelled) setStatus(String(e instanceof Error ? e.message : e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function classify(files: FileList | null) {
    if (!files || !session.current) return;
    const out: Result[] = [];
    for (const file of Array.from(files)) {
      const bmp = await decode(file);
      const t0 = performance.now();
      const logits = await run(session.current, toTensorData(bmp));
      const ms = performance.now() - t0;
      bmp.close();
      const top = topK(softmax(logits), 3).map(({ i, p }) => ({ label: labels.current[i] ?? `class ${i}`, p }));
      out.push({ name: file.name, url: URL.createObjectURL(file), ms, top });
      setResults([...out]);
    }
  }

  return (
    <PageShell
      title="Hello world ONNX"
      lede="A pretrained MobileNet, exported to ONNX, classifying your photos in the browser with onnxruntime-web."
      status={status}
    >
      <input
        type="file"
        accept="image/*,.heic,.heif"
        multiple
        disabled={!ready}
        onChange={(e) => classify(e.target.files)}
        className="file-input"
      />
      <ul className="mt-8 grid items-start gap-4 sm:grid-cols-2">
        {results.map((r) => (
          <li key={r.url} className="card overflow-hidden">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={r.url} alt={r.name} className="aspect-[4/3] w-full object-cover" />
            <div className="p-4 text-sm">
              <ol className="space-y-1">
                {r.top.map((t) => (
                  <li key={t.label} className="flex justify-between gap-4">
                    <span>{t.label}</span>
                    <span className="tabular-nums text-muted">{(t.p * 100).toFixed(1)}%</span>
                  </li>
                ))}
              </ol>
              <p className="mt-3 text-xs text-muted">{r.ms.toFixed(1)} ms inference</p>
            </div>
          </li>
        ))}
      </ul>
    </PageShell>
  );
}
