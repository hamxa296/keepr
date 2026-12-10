"""Best frame from a video (experimental add-on, branch video/best-frame).

Pick mode: video(s) in -> candidate frames + top-k picks out, next to the video (never in the repo).
  python scripts/best_frame.py VIDEO [VIDEO ...] [--ckpt kout_video/keepr_video_copy.pt] [--fps 4] [--top 3]
  -> <video folder>/keepr_frames/<video name>/
       candidates/cand_NNN_<t>s.jpg   every kept frame, full resolution
       picks/keepr_1.jpg..keepr_k.jpg, sharpest.jpg, middle.jpg
       results.json                   per-frame times, Keepr scores, sharpness

Eval mode: after you rename your favourite candidate(s) to BEST_cand_... in each candidates/ folder,
  python scripts/best_frame.py --eval <video folder>/keepr_frames [<other folder>/keepr_frames ...]
  prints aggregates only: top-1 hit rate of middle frame vs sharpest frame vs Keepr (and chance).
  Add --rescore --ckpt <other.pt> to re-score the saved candidates with another checkpoint (labels kept).

Steps: sample at --fps, drop near-duplicate neighbours, drop frames much blurrier than the clip's median,
score the rest with the Keepr scorer (hflip TTA, same as score_bursts.py), rank.
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "kout_video" / "keepr_video_copy.pt"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}


def sharpness(gray):
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_frames(path, fps, target=None):
    """Yield (time_s, bgr_frame) at roughly `fps` frames per second."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Can't open {path}. If it's HEVC/.mov from an iPhone, convert it to .mp4 (H.264) first.")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if target and n > 0:  # long clip: lower the rate so it yields about `target` frames
        fps = min(fps, target / (n / vfps))
    step = max(1, round(vfps / fps))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                yield i / vfps, fr
        i += 1
    cap.release()
    if i == 0:
        raise SystemExit(f"No frames decoded from {path} (reported {n}).")


def pick(video, args, model):
    import cv2
    out = video.parent / "keepr_frames" / video.stem
    if out.exists():
        if any(p.name.upper().startswith("BEST_") for p in (out / "candidates").glob("*")) and not args.force:
            print(f"{video.name}: skipped, already labelled (BEST_ in {out / 'candidates'}); --force to redo and lose labels")
            return
        shutil.rmtree(out)
    (out / "candidates").mkdir(parents=True)
    (out / "picks").mkdir()

    frames, prev_small = [], None
    sampled = 0
    duration = 0.0
    for t, fr in sample_frames(video, args.fps, args.target_frames):
        sampled += 1
        duration = t
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        g = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1]))) if gray.shape[1] > 640 else gray
        f = {"t": round(t, 2), "sharp": sharpness(g), "img": fr}
        if prev_small is not None and np.abs(small - prev_small).mean() < args.dup_thresh:
            if f["sharp"] > frames[-1]["sharp"]:
                frames[-1] = f  # same moment: keep the sharpest frame of the run
            continue
        prev_small = small
        frames.append(f)
        if len(frames) >= args.max_frames:
            print(f"  (stopped at --max-frames {args.max_frames}; use a shorter clip or lower --fps)")
            break
    if not frames:
        raise SystemExit(f"No frames kept from {video}")

    # middle frame: what a phone would show by default (from all kept frames, before the blur filter)
    mid_t = duration / 2
    middle = min(frames, key=lambda f: abs(f["t"] - mid_t))

    med = float(np.median([f["sharp"] for f in frames]))
    cands = [f for f in frames if f["sharp"] >= args.blur_frac * med]
    if len(cands) < args.top:  # never filter below k
        cands = sorted(frames, key=lambda f: -f["sharp"])[: max(args.top, len(cands))]
        cands.sort(key=lambda f: f["t"])

    scores = model(cands)
    for f, s in zip(cands, scores):
        f["keepr"] = s

    for k, f in enumerate(cands):
        f["name"] = f"cand_{k:03d}_{f['t']:07.2f}s.jpg"
        cv2.imwrite(str(out / "candidates" / f["name"]), f["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    ranked = sorted(cands, key=lambda f: -f["keepr"])
    for r, f in enumerate(ranked[: args.top], 1):
        shutil.copy(out / "candidates" / f["name"], out / "picks" / f"keepr_{r}.jpg")
    sharpest = max(cands, key=lambda f: f["sharp"])
    shutil.copy(out / "candidates" / sharpest["name"], out / "picks" / "sharpest.jpg")
    cv2.imwrite(str(out / "picks" / "middle.jpg"), middle["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    # map the middle frame onto a candidate for eval (nearest in time if it was filtered as blurry)
    middle_cand = min(cands, key=lambda f: abs(f["t"] - middle["t"]))

    margin = ranked[0]["keepr"] - ranked[1]["keepr"] if len(ranked) > 1 else None
    res = {
        "video": video.name, "duration_s": round(duration, 2), "sampled": sampled, "kept_after_dedup": len(frames),
        "candidates": len(cands), "fps": args.fps,
        "keepr_top": [f["name"] for f in ranked[: args.top]], "sharpest": sharpest["name"],
        "middle": middle_cand["name"], "top_margin": margin,
        "frames": [{"name": f["name"], "t": f["t"], "keepr": round(f["keepr"], 4), "sharp": round(f["sharp"], 1)} for f in cands],
    }
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"{video.name}: {sampled} sampled -> {len(frames)} after dedup -> {len(cands)} candidates. "
          f"Keepr #1 at {ranked[0]['t']}s, sharpest at {sharpest['t']}s, middle at {middle['t']}s"
          + (f", top-2 margin {margin:.3f}" if margin is not None else "") + f"\n  -> {out}")


def load_model(ckpt_path):
    import torch
    from PIL import Image
    sys.path.insert(0, str(ROOT / "src"))
    from keepr.models import build_model
    from keepr.data import build_transform
    import cv2

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    m.load_state_dict(ck["model"])
    m.eval()
    tf = build_transform(cfg["data"]["image_size"], False, cfg["data"].get("norm", "imagenet"))

    @torch.no_grad()
    def score(frames, bs=16):
        out = []
        for i in range(0, len(frames), bs):
            x = torch.stack([tf(Image.fromarray(cv2.cvtColor(f["img"], cv2.COLOR_BGR2RGB))) for f in frames[i:i + bs]])
            s = (m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2  # hflip TTA
            out += [float(v) for v in s.reshape(-1)]
        return out

    print(f"model: {Path(ckpt_path).name} (val_acc {ck.get('val_acc')})")
    return score


def evaluate(roots, model=None):
    """model: if given, re-score the saved candidate frames with it (labels kept) instead of using results.json."""
    import cv2
    rows = []
    for rj in sorted(r for root in roots for r in Path(root).glob("*/results.json")):
        res = json.loads(rj.read_text())
        cdir = rj.parent / "candidates"
        best = {p.name[len("BEST_"):] for p in cdir.iterdir() if p.name.upper().startswith("BEST_")}
        if not best:
            print(f"  skip {rj.parent.name}: no BEST_ file in candidates/")
            continue
        names = [f["name"] for f in res["frames"]]
        idx = {n: i for i, n in enumerate(names)}
        if model is not None:
            files = {p.name[len("BEST_"):] if p.name.upper().startswith("BEST_") else p.name: p for p in cdir.iterdir()}
            have = [n for n in names if n in files]  # frames deleted from candidates/ are left out
            sc = model([{"img": cv2.imread(str(files[n]))} for n in have])
            res["keepr_top"] = [have[i] for i in np.argsort(sc)[::-1][:3]]
        best_idx = {idx[b] for b in best if b in idx}
        near = lambda n: any(abs(idx[n] - b) <= 1 for b in best_idx)  # within one neighbouring candidate
        rows.append({
            "n": len(names),
            "middle": res["middle"] in best, "sharpest": res["sharpest"] in best, "keepr": res["keepr_top"][0] in best,
            "keepr_top3": any(n in best for n in res["keepr_top"][:3]),
            "middle_pm1": near(res["middle"]), "sharpest_pm1": near(res["sharpest"]), "keepr_pm1": near(res["keepr_top"][0]),
        })
    if not rows:
        raise SystemExit("Nothing to evaluate: rename your pick(s) in each candidates/ folder to BEST_<name>.")
    n = len(rows)
    acc = lambda k: f"{sum(r[k] for r in rows)}/{n} = {sum(r[k] for r in rows) / n:.2f}"
    print(json.dumps({
        "videos": n,
        "chance_top1": round(float(np.mean([1 / r["n"] for r in rows])), 3),
        "top1_exact": {"middle": acc("middle"), "sharpest": acc("sharpest"), "keepr": acc("keepr")},
        "top1_within_1_neighbour": {"middle": acc("middle_pm1"), "sharpest": acc("sharpest_pm1"), "keepr": acc("keepr_pm1")},
        "keepr_pick_in_top3": acc("keepr_top3"),
    }, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="video files or folders of videos")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--fps", type=float, default=4.0, help="frames sampled per second")
    ap.add_argument("--target-frames", type=int, default=30, help="long clips: sample fewer fps so about this many frames come out (0 = off)")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="redo videos that already have BEST_ labels (deletes them)")
    ap.add_argument("--dup-thresh", type=float, default=2.0, help="mean abs diff (0-255) on 32x32 grey below which a frame is a duplicate")
    ap.add_argument("--blur-frac", type=float, default=0.35, help="drop frames sharper than less than this fraction of the clip median")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--rescore", action="store_true", help="with --eval: re-score saved candidates with --ckpt (labels kept)")
    ap.add_argument("--eval", nargs="+", metavar="KEEPR_FRAMES_DIR", help="score labelled results (one or more keepr_frames folders, combined)")
    a = ap.parse_args()

    if a.eval:
        evaluate(a.eval, load_model(a.ckpt) if a.rescore else None)
        sys.exit()
    vids = []
    for v in map(Path, a.videos):
        vids += sorted(p for p in v.iterdir() if p.suffix.lower() in VIDEO_EXTS) if v.is_dir() else [v]
    if not vids:
        ap.error("give at least one video file or folder (or --eval DIR)")
    model = load_model(a.ckpt)
    for v in vids:
        pick(v, a, model)
