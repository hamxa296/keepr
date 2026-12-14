"use client";

import Link from "next/link";
import { Logo } from "@/components/logo";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web";
import { THRESHOLD } from "@/lib/bursts";
import { LEVELS, type Level, buildBursts, buildStructure, groupsAt } from "@/lib/events";
import { type FaceChecker, createEyeChecker } from "@/lib/eyes";
import { createFaceEmbedder } from "@/lib/faceid";
import { type Photo, median, processPhotos, sortPhotos, warmUp } from "@/lib/library";
import { type ScorerMeta, createSession, enableOrtProxy, loadScorerMeta, shippedModelUrl } from "@/lib/ort";
import {
  CLOSE_CALL, type Controls, DEFAULT_CONTROLS, PRESETS, type PresetName, type Burst, type FaceRank, applyOverrides, faceOrder,
  keepsFor, reviewBurst,
} from "@/lib/review";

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
  const eyeChecker = useRef<FaceChecker | null>(null);
  const faceEmbedder = useRef<InferenceSession | null>(null);
  const faces = useRef<Promise<void> | null>(null);
  const [facesReady, setFacesReady] = useState(false);
  const cancel = useRef({ cancelled: false });
  const [meta, setMeta] = useState<ScorerMeta | null>(null);
  const [stage, setStage] = useState<Stage>("loading");
  const [error, setError] = useState("");
  // ms: median scorer time per photo (preprocessing + model); faceMs: median face-check time per photo
  const [progress, setProgress] = useState({ done: 0, total: 0, ms: 0, faceMs: 0 });
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [failed, setFailed] = useState<string[]>([]);
  const [threshold, setThreshold] = useState(THRESHOLD.initial);
  // Grouping level (D41) and photographer controls (D42). overrides = the user's own keep / skip / rescue
  // taps, applied on top of whatever the controls pick, so they survive a change of level or preset.
  const [level, setLevel] = useState<Level>(PRESETS.casual.level);
  const [controls, setControls] = useState<Controls>(DEFAULT_CONTROLS);
  const [preset, setPreset] = useState<PresetName | null>("casual");
  const [overrides, setOverrides] = useState<Map<number, boolean>>(new Map());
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
        // The page is usable as soon as the 4 MB scorer is in (D47). The face models (~25 MB with the
        // MediaPipe runtime) load in the background; start() waits for them only if photos come first.
        await warmUp(s, m?.size ?? 224).catch(() => undefined);
        if (cancelled) return;
        setStage("ready");
        faces.current = (async () => {
          eyeChecker.current = await createEyeChecker().catch(() => null);
          // Face-ID for the person split (D34); optional too: without it, bursts are grouped as before.
          faceEmbedder.current = eyeChecker.current ? await createFaceEmbedder().catch(() => null) : null;
          // Warm-up (D36): first inference pays one-off set-up, which would land on the first photo.
          await warmUp(s, m?.size ?? 224, eyeChecker.current, faceEmbedder.current).catch(() => undefined);
          setFacesReady(true);
        })();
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
      if (!session.current) return;
      if (!files.length) {
        setError(input.length ? `None of the ${input.length} files could be read as photos.` : "No photos were selected.");
        return;
      }
      setError("");
      photos.forEach((p) => URL.revokeObjectURL(p.thumb));
      cancel.current = { cancelled: false };
      setPhotos([]);
      setOverrides(new Map());
      setStage("scoring");
      setProgress({ done: 0, total: files.length, ms: 0, faceMs: 0 });
      await faces.current;
      const ms: number[] = [], faceMs: number[] = [];
      const res = await processPhotos(
        session.current,
        meta,
        files,
        (done, total, p) => {
          if (p) {
            ms.push(p.ms);
            faceMs.push(p.stages.find + p.stages.mesh + p.stages.faceId);
          }
          setProgress({ done, total, ms: median(ms), faceMs: median(faceMs) });
        },
        cancel.current,
        eyeChecker.current,
        faceEmbedder.current,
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

  const structure = useMemo(() => buildStructure(photos), [photos]);
  const burstGroups = useMemo(() => buildBursts(photos, structure, threshold), [photos, structure, threshold]);
  const T = meta?.temperature ?? 1;
  const bursts: Burst<Photo>[] = useMemo(
    () => groupsAt(level, structure, burstGroups).map((g) => reviewBurst(g.map((i) => photos[i]), T)),
    [level, structure, burstGroups, photos, T],
  );
  const keepSet = useMemo(() => applyOverrides(keepsFor(bursts, controls, T), overrides), [bursts, controls, T, overrides]);
  const rejected = useMemo(() => bursts.flatMap((b) => b.ranked).filter((p) => !keepSet.has(p.id)), [bursts, keepSet]);
  const rescued = [...overrides.entries()].filter(([, k]) => k).length;

  function setKept(id: number, k: boolean) {
    const next = new Map(overrides);
    next.set(id, k);
    setOverrides(next);
  }
  const toggle = (id: number) => setKept(id, !keepSet.has(id));

  function applyPreset(name: PresetName) {
    const p = PRESETS[name];
    setPreset(name);
    setLevel(p.level === "event" && !structure.trust.trusted ? "scene" : p.level);
    setThreshold(p.threshold);
    setControls({ ...p.controls });
  }
  function changeControls(c: Partial<Controls>) {
    setControls({ ...controls, ...c });
    setPreset(null);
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
      className="mx-auto w-full max-w-6xl flex-1 px-5 pb-16 sm:px-8"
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
      <header className="flex h-16 items-center justify-between gap-4">
        <Link href="/" onClick={reset} aria-label="Keepr home">
          <Logo />
        </Link>
        <nav className="flex items-center gap-1 text-sm">
          <span className="mr-2 hidden items-center gap-2 rounded-full border border-line px-3 py-1.5 text-xs text-muted sm:inline-flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" /> On-device · nothing uploaded
          </span>
          <Link href="/video" className="btn-ghost h-9 px-3">
            Video
          </Link>
          <Link href="/lab" className="btn-ghost h-9 px-3">
            Lab
          </Link>
        </nav>
      </header>

      {(stage === "loading" || stage === "ready" || stage === "error") && (
        <section className="grid items-center gap-12 pt-10 pb-6 lg:grid-cols-[1.05fr_1fr] lg:gap-16 lg:pt-20">
          <div>
            <p className="text-sm font-medium tracking-wide text-accent uppercase">Burst photo culling</p>
            <h1 className="mt-4 text-[2.6rem] leading-[1.05] font-semibold tracking-tight text-balance sm:text-6xl">
              Keep the best shot of every burst.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
              Drop in a camera roll. Keepr groups near-identical shots, picks the one people would most likely keep,
              and says <span className="text-foreground">Not sure</span> when the top two are too close to call.
            </p>

            <div
              data-testid="dropzone"
              className={`mt-10 rounded-3xl border-2 border-dashed p-6 transition-colors sm:p-8 ${dragging ? "border-accent bg-accent/10" : "border-line bg-surface"}`}
            >
              <div className="flex items-center gap-4">
                <span className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-surface-2 text-accent">
                  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
                  </svg>
                </span>
                <div>
                  <p className="font-medium">Drop photos or a whole folder</p>
                  <p className="text-sm text-muted">JPEG, PNG, WebP, HEIC. Photos are processed in this browser and never uploaded.</p>
                </div>
              </div>
              <div className="mt-6 flex flex-wrap gap-3">
                <label className={`btn ${stage !== "ready" ? "pointer-events-none opacity-40" : ""}`}>
                  Choose photos
                  <input
                    type="file"
                    accept="image/*,.heic,.heif"
                    multiple
                    hidden
                    data-testid="pick-photos"
                    onChange={(e) => { start(Array.from(e.target.files ?? [])); e.target.value = ""; }}
                  />
                </label>
                <label className={`btn-secondary ${stage !== "ready" ? "pointer-events-none opacity-40" : ""}`}>
                  Choose a folder
                  <input
                    type="file"
                    hidden
                    multiple
                    {...{ webkitdirectory: "" }}
                    onChange={(e) => { start(Array.from(e.target.files ?? [])); e.target.value = ""; }}
                  />
                </label>
              </div>
              <p className="mt-4 text-sm text-muted">
                No photos handy?{" "}
                <button
                  onClick={trySamples}
                  disabled={stage !== "ready"}
                  className="cursor-pointer font-medium text-accent underline-offset-4 hover:underline disabled:opacity-40"
                >
                  Try sample photos →
                </button>
              </p>
              <p className="mt-3 text-xs text-muted">
                Picking hundreds of photos on a phone? The phone can take a minute to hand them over after you tap Done.
              </p>
              <p role="status" className="mt-5 flex items-center gap-2 text-xs text-muted">
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${stage === "ready" ? "bg-emerald-400" : stage === "error" ? "bg-red-400" : "animate-pulse bg-accent"}`}
                />
                {stage === "loading" && "Loading the photo model (once)…"}
                {stage === "ready" && <span>Model ready{facesReady ? "" : " · face checks still loading"}{meta ? <> · <span className="font-mono">{meta.run}</span></> : ""}</span>}
                {(stage === "error" || (stage === "ready" && error)) && <span className="text-foreground">{error}</span>}
              </p>
            </div>
          </div>

          <BurstPreview />
        </section>
      )}

      {(stage === "loading" || stage === "ready" || stage === "error") && (
        <section className="grid gap-4 border-t border-line pt-10 pb-4 sm:grid-cols-3">
          {[
            ["Group", "Near-identical shots are grouped into bursts. A slider sets how strict."],
            ["Pick", "A 4 MB model trained on people's choices picks the keeper, with an honest confidence."],
            ["Keep", "Tap to keep or skip, then download the keepers as one zip. Closed eyes, hidden or blurry faces push a photo down; smiles lift it."],
          ].map(([t, d], i) => (
            <div key={t} className="flex gap-4">
              <span className="font-mono text-sm text-accent">0{i + 1}</span>
              <div>
                <h2 className="font-medium">{t}</h2>
                <p className="mt-1 text-sm leading-relaxed text-muted">{d}</p>
              </div>
            </div>
          ))}
        </section>
      )}

      {stage === "scoring" && (
        <section className="mx-auto mt-24 max-w-md text-center" aria-live="polite">
          <p className="text-lg font-medium">
            {!facesReady && progress.done === 0 ? "Loading the face checks…" : <>Looking at photo {Math.min(progress.done + 1, progress.total)} of {progress.total}</>}
          </p>
          <div className="mt-4 h-2 overflow-hidden rounded-full bg-line">
            <div
              className="h-full rounded-full bg-accent transition-[width]"
              style={{ width: `${(100 * progress.done) / Math.max(1, progress.total)}%` }}
            />
          </div>
          <p className="mt-3 text-sm tabular-nums text-muted">
            {progress.ms > 0
              ? `${progress.ms.toFixed(0)} ms per photo for the model, ${progress.faceMs.toFixed(0)} ms for the face checks, on this device`
              : "Starting…"}
          </p>
          <button onClick={reset} className="btn-ghost mt-6">
            Cancel
          </button>
        </section>
      )}

      {stage === "review" && (
        <section className="mt-8">
          <div className="sticky top-0 z-10 -mx-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-line bg-background/90 px-4 py-3 backdrop-blur sm:-mx-8 sm:px-8">
            <p className="text-sm" data-testid="summary">
              <strong>{bursts.length}</strong> {groupNoun(level, bursts.length)} from{" "}
              <strong>{photos.length}</strong> photos · keeping <strong>{keepSet.size}</strong>
              {nSure > 0 && <span className="text-muted"> · {nSure} need your call</span>}
            </p>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
              <button onClick={downloadZip} disabled={!keepSet.size || zipping} className="btn">
                {zipping ? "Zipping…" : `Download ${keepSet.size} kept`}
              </button>
              <button onClick={reset} className="btn-ghost px-3">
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

          <ControlsPanel
            level={level}
            onLevel={(l) => {
              setLevel(l);
              setPreset(null);
            }}
            trusted={structure.trust.trusted}
            reason={structure.trust.reason}
            hasTimes={photos.some((p) => p.meta?.time != null)}
            threshold={threshold}
            onThreshold={(t) => {
              setThreshold(t);
              setPreset(null);
            }}
            controls={controls}
            onControls={changeControls}
            preset={preset}
            onPreset={applyPreset}
          />

          <p className="mt-4 text-sm text-muted">
            Tap a photo to keep or skip it. Your taps stay when you change the settings.
          </p>

          <div className="mt-4 space-y-6">
            {bursts.map((b) => (
              <BurstCard
                key={b.ranked.map((p) => p.id).join("-")}
                burst={b}
                keep={keepSet}
                onToggle={toggle}
                level={level}
                span={structure.trust.trusted ? timeSpan(b.ranked) : ""}
              />
            ))}
          </div>

          <RejectedTray photos={rejected} rescued={rescued} onRescue={(id) => setKept(id, true)} />

          <p className="mt-10 text-center text-xs text-muted">
            Model {meta?.run ?? "Keepr scorer"} · {progress.ms.toFixed(0)} ms per photo for the model,{" "}
            {progress.faceMs.toFixed(0)} ms for the face checks (medians, this device) · nothing
            was uploaded
          </p>
        </section>
      )}
    </main>
  );
}

const LEVEL_LABEL: Record<Level, string> = { event: "Event", scene: "Scene", person: "Person", burst: "Burst" };
const LEVEL_HINT: Record<Level, string> = {
  event: "Split where the shooting pauses for a long time or moves venue",
  scene: "One place and moment, split along the timeline",
  person: "Split when the main person changes (next speaker, next prize winner)",
  burst: "Near-identical shots",
};

function groupNoun(level: Level, n: number) {
  const w = { event: "event", scene: "scene", person: "group", burst: "burst" }[level];
  return n === 1 ? w : `${w}s`;
}

/** "14:03–14:20" from the photos' shot times (camera clock), or "" */
function timeSpan(ps: Photo[]) {
  const ts = ps.map((p) => p.meta?.time).filter((t): t is number => t != null);
  if (!ts.length) return "";
  const hm = (t: number) => new Date(t * 1000).toISOString().slice(11, 16);
  const [a, b] = [hm(Math.min(...ts)), hm(Math.max(...ts))];
  return a === b ? a : `${a}–${b}`;
}

function ControlsPanel(props: {
  level: Level;
  onLevel: (l: Level) => void;
  trusted: boolean;
  reason: string;
  hasTimes: boolean;
  threshold: number;
  onThreshold: (t: number) => void;
  controls: Controls;
  onControls: (c: Partial<Controls>) => void;
  preset: PresetName | null;
  onPreset: (p: PresetName) => void;
}) {
  const { level, controls: c } = props;
  return (
    <div className="card mt-4 space-y-4 p-4 text-sm sm:p-5" data-testid="controls">
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-1 w-20 text-muted">Preset</span>
        {(Object.keys(PRESETS) as PresetName[]).map((name) => (
          <button
            key={name}
            onClick={() => props.onPreset(name)}
            aria-pressed={props.preset === name}
            title={PRESETS[name].hint}
            className={`rounded-full border px-3 py-1 transition ${props.preset === name ? "border-accent bg-accent text-accent-ink" : "border-line hover:border-accent"}`}
          >
            {PRESETS[name].label}
          </button>
        ))}
        {props.preset === null && <span className="text-xs text-muted">Custom</span>}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-1 w-20 text-muted">Group by</span>
        <div role="radiogroup" aria-label="Group by" className="inline-flex overflow-hidden rounded-full border border-line">
          {LEVELS.map((l) => {
            const off = l === "event" && !props.trusted;
            return (
              <button
                key={l}
                role="radio"
                aria-checked={level === l}
                disabled={off}
                onClick={() => props.onLevel(l)}
                title={off ? "Needs reliable shot times" : LEVEL_HINT[l]}
                className={`px-3 py-1 transition disabled:opacity-35 ${level === l ? "bg-accent text-accent-ink" : "hover:bg-surface-2"}`}
              >
                {LEVEL_LABEL[l]}
              </button>
            );
          })}
        </div>
        <span className="text-xs text-muted">{LEVEL_HINT[level]}</span>
      </div>
      {!props.trusted && props.hasTimes && (
        <p className="text-xs text-muted" data-testid="time-note">
          {props.reason}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
        {level === "burst" && (
          <label className="flex items-center gap-2">
            <span className="text-muted">Bursts: looser</span>
            <input
              type="range"
              min={THRESHOLD.min}
              max={THRESHOLD.max}
              step={THRESHOLD.step}
              value={props.threshold}
              onChange={(e) => props.onThreshold(Number(e.target.value))}
              aria-label="Grouping strictness"
              className="w-28 accent-[var(--accent)]"
            />
            <span className="text-muted">stricter</span>
          </label>
        )}
        <label className="flex items-center gap-2">
          <span className="text-muted">Always keep top</span>
          <select
            value={c.keepTop}
            onChange={(e) => props.onControls({ keepTop: Number(e.target.value) })}
            aria-label="Keep top N per group"
            className="rounded-lg border border-line bg-surface px-2 py-1"
          >
            {[1, 2, 3, 4, 5].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-muted">Close calls: keep both</span>
          <input
            type="range"
            min={CLOSE_CALL.relaxed}
            max={CLOSE_CALL.strict}
            step={CLOSE_CALL.step}
            value={c.closeCall}
            onChange={(e) => props.onControls({ closeCall: Number(e.target.value) })}
            aria-label="Keep strictness"
            className="w-28 accent-[var(--accent)]"
          />
          <span className="text-muted">pick one</span>
        </label>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={c.protectOpen}
            onChange={(e) => props.onControls({ protectOpen: e.target.checked })}
            className="accent-[var(--accent)]"
          />
          <span>Never drop a shot where everyone&apos;s eyes are open</span>
        </label>
      </div>
    </div>
  );
}

/** Photos the settings dropped, with a Rescue button each (D42). */
function RejectedTray({ photos, rescued, onRescue }: { photos: Photo[]; rescued: number; onRescue: (id: number) => void }) {
  return (
    <details className="card mt-8 p-4 sm:p-5" data-testid="rejected">
      <summary className="cursor-pointer text-sm font-semibold">
        Rejected ({photos.length}){rescued > 0 && <span className="font-normal text-muted"> · {rescued} rescued</span>}
      </summary>
      {photos.length === 0 ? (
        <p className="mt-3 text-sm text-muted">Nothing rejected.</p>
      ) : (
        <ul className="mt-3 grid grid-cols-3 gap-3 sm:grid-cols-5 lg:grid-cols-8">
          {photos.map((p) => (
            <li key={p.id} className="text-xs">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={p.thumb} alt={p.name} className="aspect-[4/3] w-full rounded-lg bg-line object-cover" />
              <button onClick={() => onRescue(p.id)} className="btn-ghost mt-1 h-7 w-full px-2 text-xs">
                Rescue
              </button>
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}

/** Short label of what is wrong with a photo's faces, e.g. "Eyes closed ×2 · 1 face hidden" */
function faceTags(f: FaceRank) {
  const t = [];
  if (f.closed) t.push(f.closed > 1 ? `Eyes closed ×${f.closed}` : "Eyes closed");
  if (f.hidden) t.push(`${f.hidden} face${f.hidden > 1 ? "s" : ""} hidden`);
  if (f.blurry) t.push(`${f.blurry} blurry face${f.blurry > 1 ? "s" : ""}`);
  return t.join(" · ");
}

/** Why the top photo beat the runner-up on faces, or null when the faces tied and quality decided */
function faceWhy(a: FaceRank, b: FaceRank) {
  if (faceOrder(a, b) >= 0) return null;
  if (a.bad < b.bad) return "fewer closed eyes or hidden faces";
  if (a.blurry < b.blurry) return "fewer blurry faces";
  return "more smiles";
}

function BurstCard({
  burst,
  keep,
  onToggle,
  level = "burst",
  span = "",
}: {
  burst: Burst<Photo>;
  keep: Set<number>;
  onToggle: (id: number) => void;
  level?: Level;
  span?: string;
}) {
  const { ranked, faces, p, verdict } = burst;
  // The pick puts faces first (D33): say why when faces, not image quality, decided it.
  const why = ranked.length > 1 ? faceWhy(faces[0], faces[1]) : null;
  const topBad = faces[0]?.bad ?? 0;
  return (
    <article className="card p-4 sm:p-5" data-testid="burst">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">
          {verdict === "single" ? "Single photo" : `${ranked.length} photos`}
          {level !== "burst" && <span className="ml-2 font-normal text-muted">{LEVEL_LABEL[level]}</span>}
          {span && <span className="ml-2 font-normal text-muted tabular-nums">{span}</span>}
        </h2>
        {why && (
          <span className="text-sm text-muted" data-testid="face-why">
            Picked for the faces: {why}
          </span>
        )}
        {p !== null && (
          <span className="text-sm text-muted">
            {verdict === "best"
              ? `${(p * 100).toFixed(0)}% sure the first beats the second`
              : `Toss-up between the first two (${(p * 100).toFixed(0)}%), your call`}
          </span>
        )}
      </header>
      {ranked.length > 1 && topBad > 0 && (
        <p className="mt-1 text-sm" data-testid="eyes-note">
          Every photo here has someone with closed eyes or a hidden face; the pick has the fewest ({topBad}).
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
                    className={`absolute left-2 top-2 rounded-full px-2.5 py-1 text-xs font-semibold shadow-sm ${badge === "Best" ? "bg-accent text-accent-ink" : "bg-surface text-foreground"}`}
                  >
                    {badge}
                  </span>
                )}
                {faceTags(faces[i]) && (
                  <span className="absolute bottom-2 left-2 rounded-full bg-surface/90 px-2 py-0.5 text-[11px] font-medium text-foreground shadow-sm">
                    {faceTags(faces[i])}
                  </span>
                )}
                <span
                  aria-hidden
                  className={`absolute right-2 top-2 grid h-6 w-6 place-items-center rounded-full text-xs font-bold shadow-sm ${kept ? "bg-accent text-accent-ink" : "bg-surface/90 text-muted"}`}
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

/** Hero visual: a fanned burst of the sample photos with the keeper on top. Purely decorative. */
function BurstPreview() {
  const shots = [
    { src: "/demo/coffee_3.jpg", r: -9, x: -34, y: 18 },
    { src: "/demo/coffee_2.jpg", r: -3, x: -12, y: 6 },
    { src: "/demo/coffee_5.jpg", r: 5, x: 14, y: 10 },
  ];
  return (
    <div aria-hidden className="relative mx-auto hidden aspect-[5/4] w-full max-w-lg select-none lg:block">
      <div className="absolute inset-6 rounded-[2.5rem] bg-accent/10 blur-3xl" />
      {shots.map((s) => (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          key={s.src}
          src={s.src}
          alt=""
          className="absolute inset-x-10 top-10 aspect-[4/3] w-[78%] rounded-2xl border border-line object-cover opacity-60 shadow-2xl grayscale-[35%]"
          style={{ transform: `translate(${s.x}px, ${s.y}px) rotate(${s.r}deg)` }}
        />
      ))}
      <div
        className="absolute inset-x-10 top-10 w-[78%] overflow-hidden rounded-2xl border-2 border-accent shadow-2xl"
        style={{ transform: "translate(40px, 34px) rotate(2deg)" }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/demo/coffee_1.jpg" alt="" className="aspect-[4/3] w-full object-cover" />
        <span className="absolute top-3 left-3 rounded-full bg-accent px-3 py-1 text-xs font-semibold text-accent-ink">Best</span>
        <span className="absolute top-3 right-3 grid h-7 w-7 place-items-center rounded-full bg-accent text-sm font-bold text-accent-ink">✓</span>
      </div>
      <div className="absolute right-0 bottom-2 rounded-2xl border border-line bg-surface/95 px-4 py-3 text-sm shadow-xl backdrop-blur">
        <p className="font-medium">5 shots → 1 keeper</p>
        <p className="text-xs text-muted">64% sure it beats the runner-up</p>
      </div>
    </div>
  );
}
