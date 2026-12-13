"use client";

import { useEffect, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web";
import { PageShell } from "@/components/page-shell";
import { decode, isImage, toTensorData } from "@/lib/images";
import { SCORER, type ScorerMeta, createSession, loadScorerMeta, run } from "@/lib/ort";

type Scored = { name: string; url: string; score: number; ms: number };

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export default function Rank() {
  const session = useRef<InferenceSession | null>(null);
  const [meta, setMeta] = useState<ScorerMeta | null>(null);
  const [status, setStatus] = useState("Loading the Keepr scorer…");
  const [ready, setReady] = useState(false);
  const [items, setItems] = useState<Scored[]>([]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        session.current = await createSession(SCORER.url, "wasm");
        const m = await loadScorerMeta();
        if (cancelled) return;
        setMeta(m);
        setStatus(
          `${SCORER.label} loaded in ${Math.round(performance.now() - t0)} ms` +
            (m ? ` (run ${m.run}).` : ".") +
            " Pick 2 or more photos of the same scene.",
        );
        setReady(true);
      } catch (e) {
        if (!cancelled) setStatus(String(e instanceof Error ? e.message : e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function score(files: FileList | null) {
    if (!files || !session.current) return;
    const size = meta?.size ?? 224;
    const resize = meta?.resize ?? SCORER.resize;
    const out: Scored[] = [];
    for (const file of Array.from(files).filter(isImage)) {
      const bmp = await decode(file);
      const t0 = performance.now();
      const [s] = await run(session.current, toTensorData(bmp, size, resize), size);
      out.push({ name: file.name, url: URL.createObjectURL(file), score: s, ms: performance.now() - t0 });
      bmp.close();
      setItems([...out].sort((a, b) => b.score - a.score));
    }
  }

  const T = meta?.temperature ?? 1;
  const pTop = items.length > 1 ? sigmoid((items[0].score - items[1].score) / T) : null;

  return (
    <PageShell
      title="Rank a burst"
      lede="Our trained scorer (EfficientNet-B0, Phototriage) gives each photo a score; the highest is marked Best. The percentage is the calibrated chance that people prefer it over the runner-up."
      status={status}
    >
      <input
        type="file"
        accept="image/*,.heic,.heif"
        multiple
        disabled={!ready}
        onChange={(e) => score(e.target.files)}
        className="file-input"
      />
      {pTop !== null && (
        <p className="mt-4 text-sm">
          Best beats the runner-up with probability <strong>{(pTop * 100).toFixed(0)}%</strong>
          {T !== 1 ? ` (temperature ${T.toFixed(2)})` : ""}.
        </p>
      )}
      <ul className="mt-8 grid items-start gap-4 sm:grid-cols-3">
        {items.map((r, i) => (
          <li key={r.url} className="card overflow-hidden">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={r.url} alt={r.name} className="aspect-[4/3] w-full object-cover" />
            <div className="flex items-center justify-between gap-2 p-3 text-sm">
              <span className="truncate">
                {i === 0 && items.length > 1 && <span className="mr-2 font-semibold text-accent">Best</span>}
                {r.name}
              </span>
              <span className="tabular-nums text-muted">
                {r.score.toFixed(2)} · {r.ms.toFixed(0)} ms
              </span>
            </div>
          </li>
        ))}
      </ul>
    </PageShell>
  );
}
