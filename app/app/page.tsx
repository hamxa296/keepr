"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import type { InferenceSession } from "onnxruntime-web";
import { THRESHOLD, groupBursts, similarity } from "@/lib/bursts";
import { createEyeChecker } from "@/lib/eyes";
import { type Photo, processPhotos, sortPhotos } from "@/lib/library";
import { type ScorerMeta, createSession, enableOrtProxy, loadScorerMeta, shippedModelUrl } from "@/lib/ort";
import { type Burst, defaultKeeps, reviewBurst } from "@/lib/review";

type Stage = "loading" | "ready" | "scoring" | "review" | "error";

/** Files from a drop: walks dropped folders too. */
async function filesFromDrop(dt: DataTransfer): Promise<File[]> {
  const entries = Array.from(dt.items)
    .map((it) => it.webkitGetAsEntry?.())
    .filter((e): e is FileSystemEntry => !!e);
  if (!entries.length) return Array.from(dt.files);
  const out: File[] = [];
  const walk = async (e: FileSystemEntry): Promise<void> => {
    if (e.isFile) {
      out.push(await new Promise<File>((res, rej) => (e as FileSystemFileEntry).file(res, rej)));
    } else if (e.isDirectory) {
      const reader = (e as FileSystemDirectoryEntry).createReader();
      let batch: FileSystemEntry[];
      do {
        batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
        for (const c of batch) await walk(c);
      } while (batch.length);
    }
  };
  for (const e of entries) await walk(e);
  return out;
}

export default function Home() {
  const session = useRef<InferenceSession | null>(null);
  const eyeChecker = useRef<FaceLandmarker | null>(null);
  const cancel = useRef({ cancelled: false });
  const [meta, setMeta] = useState<ScorerMeta | null>(null);
  const [stage, setStage] = useState<Stage>("loading");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState({ done: 0, total: 0, ms: 0 });
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [failed, setFailed] = useState<string[]>([]);
  const [threshold, setThreshold] = useState(THRESHOLD.initial);
  const [keep, setKeep] = useState<Set<number>>(new Set());
  const [touched, setTouched] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [hasEmbed, setHasEmbed] = useState(true);
  const [zipping, setZipping] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        enableOrtProxy();
        const m = await loadScorerMeta();
        const s = await createSession(shippedModelUrl(m), "wasm");
        if (cancelled) return;
        session.current = s;
        setMeta(m);
        setHasEmbed(s.outputNames.includes("embed"));
        // The closed-eye check is optional: if MediaPipe fails to load, the app works without it.
        eyeChecker.current = await createEyeChecker().catch(() => null);
        if (cancelled) return;
        setStage("ready");
      } catch (e) {
        if (cancelled) return;
        setError(String(e instanceof Error ? e.message : e));
        setStage("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const start = useCallback(
    async (input: File[]) => {
      const files = sortPhotos(input);
      if (!session.current || !files.length) return;
      photos.forEach((p) => URL.revokeObjectURL(p.thumb));
      cancel.current = { cancelled: false };
      setPhotos([]);
      setTouched(false);
      setStage("scoring");
      setProgress({ done: 0, total: files.length, ms: 0 });
      let msSum = 0;
      const res = await processPhotos(
        session.current,
        meta,
        files,
        (done, total, p) => {
          if (p) msSum += p.ms;
          setProgress({ done, total, ms: msSum / Math.max(1, done) });
        },
        cancel.current,
        eyeChecker.current,
      );
      setPhotos(res.photos);
      setFailed(res.failed);
      setStage(res.photos.length ? "review" : "ready");
    },
    [meta, photos],
  );

  async function trySamples() {
    const names: string[] = await (await fetch("/demo/index.json")).json();
    const files = await Promise.all(
      names.map(async (n) => new File([await (await fetch(`/demo/${n}`)).blob()], n, { type: "image/jpeg" })),
    );
    start(files);
  }

  const S = useMemo(() => similarity(photos), [photos]);
  const T = meta?.temperature ?? 1;
  const bursts: Burst<Photo>[] = useMemo(
    () => groupBursts(S, threshold).map((g) => reviewBurst(g.map((i) => photos[i]), T)),
    [S, threshold, photos, T],
  );
  // Until the user changes a choice, the keep set follows the grouping (and the slider).
  const keepSet = touched ? keep : defaultKeeps(bursts);

  function toggle(id: number) {
    const next = new Set(keepSet);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setKeep(next);
    setTouched(true);
  }

  async function downloadZip() {
    setZipping(true);
    const { zip } = await import("fflate");
    const kept = photos.filter((p) => keepSet.has(p.id));
    const entries: Record<string, [Uint8Array, { level: 0 }]> = {};
    for (const p of kept) {
      let name = p.name;
      for (let k = 2; name in entries; k++) name = p.name.replace(/(\.[^.]*)?$/, `-${k}$1`);
      entries[name] = [new Uint8Array(await p.file.arrayBuffer()), { level: 0 }];
    }
    zip(entries, (err, data) => {
      setZipping(false);
      if (err) return setError(String(err));
      const url = URL.createObjectURL(new Blob([data as BlobPart], { type: "application/zip" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = `keepr-${kept.length}-photos.zip`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    });
  }

  function reset() {
    cancel.current.cancelled = true;
    photos.forEach((p) => URL.revokeObjectURL(p.thumb));
    setPhotos([]);
    setFailed([]);
    setStage("ready");
  }

  const nSure = bursts.filter((b) => b.verdict === "not-sure").length;
  const canPick = stage === "ready" || stage === "review";

  return (
    <main
      className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-8 sm:py-12"
      onDragOver={(e) => {
        e.preventDefault();
        if (canPick) setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={async (e) => {
        e.preventDefault();
        setDragging(false);
        if (canPick) start(await filesFromDrop(e.dataTransfer));
      }}
    >
      <header className="flex items-center justify-between gap-4">
        <Link href="/" onClick={reset} className="text-2xl font-semibold tracking-tight">
          Keepr
        </Link>
        <nav className="flex items-center gap-5 text-sm text-muted">
          <Link href="/lab" className="hover:text-foreground">
            Lab
          </Link>
        </nav>
      </header>

      {(stage === "loading" || stage === "ready" || stage === "error") && (
        <section className="mt-10 sm:mt-16">
          <h1 className="max-w-2xl text-4xl font-semibold tracking-tight sm:text-5xl">
            Keep the best shot of every burst.
          </h1>
          <p className="mt-4 max-w-xl text-lg text-muted">
            Drop in a camera roll. Keepr groups near-identical shots, picks the one people would most likely keep,
            and says <em>Not sure</em> when the top two are too close to call. It all runs in your browser, so your
            photos never leave this device.
          </p>
          <div
            className={`mt-10 flex flex-col items-center justify-center gap-5 rounded-3xl border-2 border-dashed px-6 py-14 text-center transition-colors ${dragging ? "border-accent bg-accent/5" : "border-line"}`}
          >
            <p className="text-lg font-medium">Drop photos or a folder here</p>
            <div className="flex flex-wrap items-center justify-center gap-3">
              <label className={`btn cursor-pointer ${stage !== "ready" ? "pointer-events-none opacity-50" : ""}`}>
                Choose photos
                <input
                  type="file"
                  accept="image/*"
                  multiple
                  hidden
                  data-testid="pick-photos"
                  onChange={(e) => start(Array.from(e.target.files ?? []))}
                />
              </label>
              <label
                className={`cursor-pointer rounded-full border border-line px-5 py-2.5 text-sm font-medium hover:border-foreground/30 ${stage !== "ready" ? "pointer-events-none opacity-50" : ""}`}
              >
                Choose a folder
                <input
                  type="file"
                  hidden
                  multiple
                  {...{ webkitdirectory: "" }}
                  onChange={(e) => start(Array.from(e.target.files ?? []))}
                />
              </label>
              <button
                onClick={trySamples}
                disabled={stage !== "ready"}
                className="px-3 py-2.5 text-sm font-medium text-accent underline-offset-4 hover:underline disabled:opacity-50"
              >
                Try sample photos
              </button>
            </div>
            <p role="status" className="text-sm text-muted">
              {stage === "loading" && "Loading the model (4 MB, once)…"}
              {stage === "ready" &&
                `Model ready${meta ? `: ${meta.run}` : ""}. JPEG, PNG and WebP work everywhere; HEIC only where your browser opens it.`}
              {stage === "error" && <span className="text-foreground">{error}</span>}
            </p>
          </div>
        </section>
      )}

      {stage === "scoring" && (
        <section className="mx-auto mt-24 max-w-md text-center" aria-live="polite">
          <p className="text-lg font-medium">
            Looking at photo {Math.min(progress.done + 1, progress.total)} of {progress.total}
          </p>
          <div className="mt-4 h-2 overflow-hidden rounded-full bg-line">
            <div
              className="h-full rounded-full bg-accent transition-[width]"
              style={{ width: `${(100 * progress.done) / Math.max(1, progress.total)}%` }}
            />
          </div>
          <p className="mt-3 text-sm tabular-nums text-muted">
            {progress.ms > 0 ? `${progress.ms.toFixed(0)} ms per photo, on this device` : "Starting…"}
          </p>
          <button onClick={reset} className="mt-6 text-sm text-muted underline-offset-4 hover:underline">
            Cancel
          </button>
        </section>
      )}

      {stage === "review" && (
        <section className="mt-8">
          <div className="sticky top-0 z-10 -mx-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-line bg-background/90 px-4 py-3 backdrop-blur sm:-mx-8 sm:px-8">
            <p className="text-sm" data-testid="summary">
              <strong>{bursts.length}</strong> {bursts.length === 1 ? "burst" : "bursts"} from{" "}
              <strong>{photos.length}</strong> photos · keeping <strong>{keepSet.size}</strong>
              {nSure > 0 && <span className="text-muted"> · {nSure} need your call</span>}
            </p>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
              <label className="flex items-center gap-2 text-sm">
                <span className="text-muted">Looser</span>
                <input
                  type="range"
                  min={THRESHOLD.min}
                  max={THRESHOLD.max}
                  step={THRESHOLD.step}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  aria-label="Grouping strictness"
                  className="w-32 accent-[var(--accent)]"
                />
                <span className="text-muted">Stricter</span>
              </label>
              <button onClick={downloadZip} disabled={!keepSet.size || zipping} className="btn">
                {zipping ? "Zipping…" : `Download ${keepSet.size} kept`}
              </button>
              <button onClick={reset} className="text-sm text-muted underline-offset-4 hover:underline">
                Start over
              </button>
            </div>
          </div>

          {(failed.length > 0 || !hasEmbed) && (
            <div className="mt-4 space-y-1 text-sm text-muted">
              {failed.length > 0 && (
                <p>
                  Skipped {failed.length} file{failed.length > 1 ? "s" : ""} this browser can&apos;t open:{" "}
                  {failed.slice(0, 5).join(", ")}
                  {failed.length > 5 ? "…" : ""}
                </p>
              )}
              {!hasEmbed && (
                <p>
                  This model file has no <code>embed</code> output, so bursts are grouped by colour layout only.
                  Re-export it with <code>python -m keepr.export</code>.
                </p>
              )}
            </div>
          )}

          <p className="mt-4 text-sm text-muted">Tap a photo to keep or skip it.</p>

          <div className="mt-4 space-y-6">
            {bursts.map((b) => (
              <BurstCard key={b.ranked.map((p) => p.id).join("-")} burst={b} keep={keepSet} onToggle={toggle} />
            ))}
          </div>

          <p className="mt-10 text-center text-xs text-muted">
            Model {meta?.run ?? "Keepr scorer"} · {progress.ms.toFixed(0)} ms per photo on this device · nothing
            was uploaded
          </p>
        </section>
      )}
    </main>
  );
}

function BurstCard({
  burst,
  keep,
  onToggle,
}: {
  burst: Burst<Photo>;
  keep: Set<number>;
  onToggle: (id: number) => void;
}) {
  const { ranked, p, verdict } = burst;
  const closed = (r: Photo) => !!r.eyes && r.eyes.closed > 0;
  const openAlt = ranked.findIndex((r) => r.eyes && r.eyes.faces > 0 && r.eyes.closed === 0);
  const topClosed = ranked.length > 1 && closed(ranked[0]) && openAlt > 0;
  return (
    <article className="card p-4" data-testid="burst">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">
          {verdict === "single" ? "Single photo" : `${ranked.length} photos`}
        </h2>
        {p !== null && (
          <span className="text-sm text-muted">
            {verdict === "best"
              ? `${(p * 100).toFixed(0)}% sure the first beats the second`
              : `Toss-up between the first two (${(p * 100).toFixed(0)}%), your call`}
          </span>
        )}
      </header>
      {topClosed && (
        <p className="mt-1 text-sm" data-testid="eyes-note">
          Eyes look closed in the top photo. Photo {openAlt + 1} has everyone&apos;s eyes open.
        </p>
      )}
      <ul className="mt-3 grid grid-cols-2 items-start gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {ranked.map((r, i) => {
          const kept = keep.has(r.id);
          const badge =
            verdict === "best" && i === 0 ? "Best" : verdict === "not-sure" && i < 2 ? "Not sure" : null;
          return (
            <li key={r.id}>
              <button
                onClick={() => onToggle(r.id)}
                aria-pressed={kept}
                title={kept ? "Kept: tap to skip" : "Skipped: tap to keep"}
                className={`relative block w-full overflow-hidden rounded-xl border-2 text-left transition ${kept ? "border-accent" : "border-transparent"}`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={r.thumb}
                  alt={r.name}
                  className={`aspect-[4/3] w-full bg-line object-cover transition ${kept ? "" : "opacity-45 grayscale-[40%]"}`}
                />
                {badge && (
                  <span
                    className={`absolute left-2 top-2 rounded-full px-2.5 py-1 text-xs font-semibold shadow-sm ${badge === "Best" ? "bg-accent text-white" : "bg-surface text-foreground"}`}
                  >
                    {badge}
                  </span>
                )}
                {closed(r) && (
                  <span className="absolute bottom-2 left-2 rounded-full bg-surface/90 px-2 py-0.5 text-[11px] font-medium text-foreground shadow-sm">
                    Eyes closed
                  </span>
                )}
                <span
                  aria-hidden
                  className={`absolute right-2 top-2 grid h-6 w-6 place-items-center rounded-full text-xs font-bold shadow-sm ${kept ? "bg-accent text-white" : "bg-surface/90 text-muted"}`}
                >
                  {kept ? "✓" : ""}
                </span>
              </button>
              <p className="mt-1 truncate px-0.5 text-xs text-muted" title={r.name}>
                {r.name}
              </p>
            </li>
          );
        })}
      </ul>
    </article>
  );
}
