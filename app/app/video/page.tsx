"use client";

// Best frame from a video (D38). Everything runs in the browser: the video is decoded by a <video>
// element, frames are drawn to a canvas, scored by the shipped Keepr scorer and never uploaded.
// Same steps and settings as scripts/best_frame.py (lib/video.ts).

import { useEffect, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web";
import { PageShell } from "@/components/page-shell";
import { type FaceChecker, checkEyes, createEyeChecker } from "@/lib/eyes";
import { toTensorData } from "@/lib/images";
import { SCORER, type ScorerMeta, createSession, enableOrtProxy, loadScorerMeta, run, shippedModelUrl } from "@/lib/ort";
import {
  VIDEO, type Frame, flipTensor, frameFileName, grey, isVideo, laplacianVar, rankByScore, sampleTimes, selectCandidates,
} from "@/lib/video";

type VFrame = Frame & { blob: Blob; url: string; closedEyes?: number | null };
type Result = {
  name: string;
  duration: number;
  width: number;
  height: number;
  frames: VFrame[];
  candidates: number[];
  ranked: number[];
  ms: number;
};

function seek(v: HTMLVideoElement, t: number) {
  return new Promise<void>((resolve, reject) => {
    const done = () => { v.removeEventListener("seeked", done); v.removeEventListener("error", fail); resolve(); };
    const fail = () => { v.removeEventListener("seeked", done); v.removeEventListener("error", fail); reject(new Error("seek failed")); };
    v.addEventListener("seeked", done);
    v.addEventListener("error", fail);
    v.currentTime = t;
  });
}

function loadVideo(url: string) {
  return new Promise<HTMLVideoElement>((resolve, reject) => {
    const v = document.createElement("video");
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.onloadeddata = () => resolve(v);
    v.onerror = () =>
      reject(new Error("This browser can't decode that video. iPhone HEVC (.mov) often fails: export it as H.264 .mp4 first."));
    v.src = url;
  });
}

export default function VideoPage() {
  const session = useRef<InferenceSession | null>(null);
  const eyeChecker = useRef<FaceChecker | null>(null);
  const [meta, setMeta] = useState<ScorerMeta | null>(null);
  const [status, setStatus] = useState("Loading the Keepr scorer…");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [chosen, setChosen] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        enableOrtProxy();
        const m = await loadScorerMeta();
        const s = await createSession(shippedModelUrl(m), "wasm");
        eyeChecker.current = await createEyeChecker().catch(() => null); // optional: only flags closed eyes on the picks
        if (cancelled) return;
        session.current = s;
        setMeta(m);
        setReady(true);
        setStatus("Pick a short video (people, pets, anything moving). It stays on this device.");
      } catch (e) {
        if (!cancelled) setStatus(String(e instanceof Error ? e.message : e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // free the frame previews when a new video replaces them
  useEffect(() => () => result?.frames.forEach((f) => URL.revokeObjectURL(f.url)), [result]);

  async function analyse(file: File | undefined) {
    if (!file || !session.current) return;
    if (!isVideo(file)) {
      setStatus(`${file.name} is not a video.`);
      return;
    }
    setBusy(true);
    setResult(null);
    setChosen(null);
    const src = URL.createObjectURL(file);
    try {
      const t0 = performance.now();
      const v = await loadVideo(src);
      const W = v.videoWidth, H = v.videoHeight;
      const size = meta?.size ?? 224;
      const resize = meta?.resize ?? SCORER.resize;
      const full = new OffscreenCanvas(W, H);
      const fctx = full.getContext("2d", { willReadFrequently: true })!;
      const sw = Math.min(W, VIDEO.sharpWidth), sh = Math.round((H * sw) / W);
      const sharpC = new OffscreenCanvas(sw, sh);
      const sctx = sharpC.getContext("2d", { willReadFrequently: true })!;
      const tiny = new OffscreenCanvas(32, 32);
      const tctx = tiny.getContext("2d", { willReadFrequently: true })!;
      sctx.imageSmoothingQuality = tctx.imageSmoothingQuality = "high";

      const times = sampleTimes(v.duration);
      const frames: VFrame[] = [];
      for (const [k, t] of times.entries()) {
        setStatus(`Reading frame ${k + 1} of ${times.length}…`);
        await seek(v, t);
        fctx.drawImage(v, 0, 0, W, H);
        sctx.drawImage(full, 0, 0, sw, sh);
        const sharp = laplacianVar(grey(sctx.getImageData(0, 0, sw, sh).data, sw, sh), sw, sh);
        tctx.drawImage(full, 0, 0, 32, 32);
        const small = grey(tctx.getImageData(0, 0, 32, 32).data, 32, 32);
        const x = toTensorData(full, size, resize, meta?.mean, meta?.std);
        const xf = flipTensor(x, size); // hflip TTA, as evaluated; made first because the ORT worker takes x's buffer
        const [a] = await run(session.current, x, size);
        const [b] = await run(session.current, xf, size);
        const blob = await full.convertToBlob({ type: "image/jpeg", quality: 0.95 });
        frames.push({ t, sharp, small, score: (a + b) / 2, blob, url: URL.createObjectURL(blob) });
      }
      const candidates = selectCandidates(frames);
      const ranked = rankByScore(frames, candidates);
      if (eyeChecker.current) {
        for (const i of ranked.slice(0, VIDEO.top)) {
          try {
            const bmp = await createImageBitmap(frames[i].blob);
            frames[i].closedEyes = (await checkEyes(eyeChecker.current, bmp)).closed;
            bmp.close();
          } catch {
            frames[i].closedEyes = null;
          }
        }
      }
      const ms = performance.now() - t0;
      setResult({ name: file.name, duration: v.duration, width: W, height: H, frames, candidates, ranked, ms });
      setChosen(ranked[0] ?? null);
      setStatus(
        `${file.name}: ${v.duration.toFixed(1)} s, ${times.length} frames read, ${candidates.length} candidates after ` +
          `removing repeats and blurry frames, done in ${(ms / 1000).toFixed(1)} s.`,
      );
    } catch (e) {
      setStatus(String(e instanceof Error ? e.message : e));
    } finally {
      URL.revokeObjectURL(src);
      setBusy(false);
    }
  }

  function download(i: number) {
    if (!result) return;
    const a = document.createElement("a");
    a.href = result.frames[i].url;
    a.download = frameFileName(result.name, result.frames[i].t);
    a.click();
  }

  const top = result ? result.ranked.slice(0, VIDEO.top) : [];
  const pick = chosen !== null && result ? result.frames[chosen] : null;

  return (
    <PageShell
      back={{ href: "/", label: "Keepr" }}
      title="Best frame from a video"
      lede="Keepr reads a short clip a few frames a second, skips repeats and blurry frames, and ranks the rest with the same on-device scorer as the photo app. Save the frame you like as a full-resolution photo."
      status={status}
    >
      <input
        type="file"
        accept="video/*"
        disabled={!ready || busy}
        onChange={(e) => analyse(e.target.files?.[0])}
        className="file-input"
        data-testid="video-input"
      />

      {result && pick && (
        <section className="mt-8 grid items-start gap-6 lg:grid-cols-[1.4fr_1fr]">
          <figure className="card overflow-hidden">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={pick.url} alt={`Frame at ${pick.t.toFixed(2)} s`} className="max-h-[70vh] w-full bg-black object-contain" />
            <figcaption className="flex flex-wrap items-center justify-between gap-3 p-4 text-sm">
              <span>
                {chosen === result.ranked[0] && <span className="mr-2 font-semibold text-accent">Keepr pick</span>}
                {pick.t.toFixed(2)} s · {result.width}×{result.height}
                {pick.closedEyes ? <span className="ml-2 text-amber-400">closed eyes</span> : null}
              </span>
              <button className="btn h-9 px-4" onClick={() => download(chosen!)} data-testid="download">
                Save this frame
              </button>
            </figcaption>
          </figure>

          <div>
            <h2 className="font-semibold">Top {top.length}</h2>
            <ol className="mt-3 grid grid-cols-3 gap-3 lg:grid-cols-1" data-testid="top-frames">
              {top.map((i, r) => (
                <li key={i}>
                  <button
                    onClick={() => setChosen(i)}
                    className={`card flex w-full items-center gap-3 overflow-hidden text-left text-sm lg:p-2 ${chosen === i ? "border-accent" : ""}`}
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={result.frames[i].url} alt="" className="aspect-square w-full bg-black object-contain lg:w-24 lg:rounded" />
                    <span className="hidden lg:block">
                      <strong>#{r + 1}</strong> · {result.frames[i].t.toFixed(2)} s
                      {result.frames[i].closedEyes ? <span className="block text-amber-400">closed eyes</span> : null}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </div>
        </section>
      )}

      {result && (
        <section className="mt-10">
          <h2 className="font-semibold">All candidates</h2>
          <p className="mt-1 text-sm text-muted">In time order. Tap one to look at it or save it instead.</p>
          <ul className="mt-3 grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-8">
            {result.candidates.map((i) => (
              <li key={i}>
                <button
                  onClick={() => setChosen(i)}
                  className={`block w-full overflow-hidden rounded border ${chosen === i ? "border-accent" : "border-line"}`}
                  title={`${result.frames[i].t.toFixed(2)} s · score ${result.frames[i].score.toFixed(2)}`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={result.frames[i].url} alt="" className="aspect-square w-full bg-black object-contain" />
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="mt-12 max-w-2xl text-sm text-muted">
        <h2 className="font-semibold text-foreground">How well does it work?</h2>
        <p className="mt-2">
          On 24 of our own phone clips, each labelled by hand, the shipped model chose our favourite frame in 9 (38%),
          against 7 (29%) for simply taking the sharpest frame and 0 for the middle frame a phone shows by default
          (chance about 6%). It is best at skipping motion blur and mid-movement frames; it does not know your taste, so
          check the other two picks too. Long clips are read at fewer frames per second (about {VIDEO.targetFrames} frames
          in all).
        </p>
      </section>
    </PageShell>
  );
}
