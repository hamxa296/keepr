"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web";
import { PageShell } from "@/components/page-shell";
import { decode, isImage, toTensorData } from "@/lib/images";
import { SCORER, type ScorerMeta, createSession, loadScorerMeta, runScorer } from "@/lib/ort";
import {
  NOT_SURE_BELOW,
  THRESHOLD,
  colourLayout,
  groupBursts,
  sigmoid,
  similarity,
  type Features,
} from "@/lib/bursts";

type Photo = Features & { name: string; url: string; score: number; ms: number };

export default function Bursts() {
  const session = useRef<InferenceSession | null>(null);
  const [meta, setMeta] = useState<ScorerMeta | null>(null);
  const [status, setStatus] = useState("Loading the Keepr scorer…");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [threshold, setThreshold] = useState(THRESHOLD.initial);
  const [hasEmbed, setHasEmbed] = useState(true);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t0 = performance.now();
        session.current = await createSession(SCORER.url, "wasm");
        const m = await loadScorerMeta();
        if (cancelled) return;
        setMeta(m);
        setHasEmbed(session.current.outputNames.includes("embed"));
        setStatus(
          `${SCORER.label} loaded in ${Math.round(performance.now() - t0)} ms` +
            (m ? ` (run ${m.run}).` : ".") +
            " Pick a batch of photos: several bursts mixed together is the real use.",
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

  async function load(files: FileList | null) {
    if (!files || !session.current) return;
    setBusy(true);
    const size = meta?.size ?? 224;
    const resize = meta?.resize ?? SCORER.resize;
    const list = Array.from(files)
      .filter(isImage)
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const out: Photo[] = [];
    for (const [i, file] of list.entries()) {
      setStatus(`Scoring photo ${i + 1} of ${list.length}…`);
      const bmp = await decode(file);
      const t0 = performance.now();
      const { score, embed } = await runScorer(session.current, toTensorData(bmp, size, resize), size);
      const ms = performance.now() - t0;
      out.push({ name: file.name, url: URL.createObjectURL(file), score, embed, layout: colourLayout(bmp), ms });
      bmp.close();
    }
    const avg = out.reduce((s, p) => s + p.ms, 0) / Math.max(out.length, 1);
    setPhotos(out);
    setStatus(`Scored ${out.length} photos, ${avg.toFixed(1)} ms per photo on average (model only, wasm).`);
    setBusy(false);
  }

  const S = useMemo(() => similarity(photos), [photos]);
  const groups = useMemo(() => groupBursts(S, threshold), [S, threshold]);
  const T = meta?.temperature ?? 1;

  return (
    <PageShell
      title="Bursts"
      lede="Drop in a camera roll. Keepr groups near-identical shots into bursts and marks the photo people would most likely keep in each. When the top two are too close to call, it says Not sure instead of guessing."
      status={status}
    >
      <div className="flex flex-wrap items-center gap-x-8 gap-y-4">
        <input
          type="file"
          accept="image/*"
          multiple
          disabled={!ready || busy}
          onChange={(e) => load(e.target.files)}
          className="file-input"
        />
        <label className="flex items-center gap-3 text-sm">
          <span className="text-muted">Same event</span>
          <input
            type="range"
            min={THRESHOLD.min}
            max={THRESHOLD.max}
            step={THRESHOLD.step}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            aria-label="Grouping strictness"
            className="w-40 accent-[var(--accent)]"
          />
          <span className="text-muted">Exact burst</span>
          <span className="tabular-nums text-muted">{threshold.toFixed(2)}</span>
        </label>
      </div>
      {!hasEmbed && (
        <p className="mt-4 text-sm text-muted">
          This model file has no <code>embed</code> output, so grouping uses colour layout only. Re-export with{" "}
          <code>python -m keepr.export</code> to group by content too.
        </p>
      )}

      {photos.length > 0 && (
        <p className="mt-6 text-sm">
          <strong>{groups.length}</strong> {groups.length === 1 ? "burst" : "bursts"} from {photos.length} photos.
        </p>
      )}

      <div className="mt-4 space-y-8">
        {groups.map((g, gi) => {
          const ranked = g.map((i) => photos[i]).sort((a, b) => b.score - a.score);
          const p = ranked.length > 1 ? sigmoid((ranked[0].score - ranked[1].score) / T) : null;
          const sure = p === null || p >= NOT_SURE_BELOW;
          return (
            <section key={g.join("-")} className="card p-4">
              <header className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="font-semibold">
                  Burst {gi + 1} <span className="font-normal text-muted">· {ranked.length} photos</span>
                </h2>
                {p !== null && (
                  <span className="text-sm text-muted">
                    {sure
                      ? `Best beats the runner-up with probability ${(p * 100).toFixed(0)}%`
                      : `Top two are a toss-up (${(p * 100).toFixed(0)}%), check them yourself`}
                  </span>
                )}
              </header>
              <ul className="mt-4 grid items-start gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
                {ranked.map((r, i) => {
                  const badge = i === 0 && ranked.length > 1 ? (sure ? "Best" : "Not sure") : i === 1 && !sure ? "Not sure" : null;
                  return (
                    <li
                      key={r.url}
                      className={`relative overflow-hidden rounded-xl border ${i === 0 && sure && ranked.length > 1 ? "border-accent border-2" : "border-line"}`}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={r.url} alt={r.name} className={`aspect-[4/3] w-full object-cover ${i > 0 && sure ? "opacity-70" : ""}`} />
                      {badge && (
                        <span
                          className={`absolute left-2 top-2 rounded-full px-2.5 py-1 text-xs font-semibold ${badge === "Best" ? "bg-accent text-white" : "bg-surface/90 text-foreground"}`}
                        >
                          {badge}
                        </span>
                      )}
                      <div className="flex items-center justify-between gap-2 px-2 py-1.5 text-xs">
                        <span className="truncate">{r.name}</span>
                        <span className="tabular-nums text-muted">{r.score.toFixed(2)}</span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </section>
          );
        })}
      </div>
    </PageShell>
  );
}
