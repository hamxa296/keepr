"""Make phototriage-256: every Phototriage image with its short side resized to 256 px.

Run on Kaggle through the launcher notebook (CPU session is enough):

    python -m keepr.resize

Rules (see docs/dataset_exploration_report.md, section 1):
  * short side -> 256 px, aspect ratio kept, never upscaled (no source image is below 256)
  * converted to RGB (the 11,104 RGBA PNGs are fully opaque, so dropping alpha loses nothing)
  * saved as real JPEG, quality 95, same relative path and file name as the original
  * EXIF orientation applied (no image is rotated today; this keeps it safe), metadata stripped
  * annotation files (pair lists, README, .mat, review JSON) copied unchanged, so the new
    dataset is self-contained

The original dataset is only read. Output goes to --out (default /kaggle/working/phototriage-256):
    <same folders and file names as the original>
    _preprocessing/manifest.csv      one row per image: source size/format, output size, status
    _preprocessing/preprocessing.json settings, counts, versions, git commit, verification result
    _preprocessing/before_after.png  a few originals next to their resized versions

The script is safe to rerun: finished images are kept and only missing or broken ones are
redone (pass --overwrite to redo everything). It exits with an error if verification fails.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: the before/after figure is saved as PNG
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from keepr.explore import IMAGE_EXTENSIONS, KAGGLE_INPUT, log, resolve_root, section  # noqa: E402

REPORT_DIR = "_preprocessing"


def target_size(width, height, short_side):
    """New (w, h) so that min(w, h) == short_side and the aspect ratio is kept."""
    if min(width, height) <= short_side:
        return width, height  # never upscale
    scale = short_side / min(width, height)
    if width <= height:
        return short_side, max(short_side, round(height * scale))
    return max(short_side, round(width * scale)), short_side


def process_one(src_root, out_root, rel_path, short_side, quality, overwrite, previous=None):
    """Resize one image. Never raises: the result (and any error) is returned as a dict.
    `previous` is this image's row from an earlier run's manifest (used when the output is kept)."""
    src, dst = src_root / rel_path, out_root / rel_path
    row = {"rel_path": rel_path, "status": None, "error": None, "src_format": None, "src_mode": None,
           "src_w": None, "src_h": None, "out_w": None, "out_h": None, "out_bytes": None,
           "upscale_skipped": False, "alpha_composited": False}
    try:
        if dst.exists() and not overwrite:
            with Image.open(dst) as done:
                done.load()
                w, h = done.size
            if done.format == "JPEG" and done.mode == "RGB" and min(w, h) <= short_side:
                with Image.open(src) as img:
                    row.update(src_format=img.format, src_mode=img.mode, src_w=img.width, src_h=img.height)
                row.update(status="kept_existing", out_w=w, out_h=h, out_bytes=dst.stat().st_size,
                           upscale_skipped=min(row["src_w"], row["src_h"]) < short_side,
                           alpha_composited=bool((previous or {}).get("alpha_composited", False)))
                return row
        with Image.open(src) as img:
            row.update(src_format=img.format, src_mode=img.mode, src_w=img.width, src_h=img.height)
            img = ImageOps.exif_transpose(img)
            if "A" in img.getbands():
                rgba = img.convert("RGBA")
                if rgba.getchannel("A").getextrema()[0] < 255:
                    # Not expected (exploration found none), but handled: put it on white.
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(background, rgba)
                    row["alpha_composited"] = True
            img = img.convert("RGB")
            new_size = target_size(img.width, img.height, short_side)
            row["upscale_skipped"] = min(img.size) < short_side
            if new_size != img.size:
                img = img.resize(new_size, Image.Resampling.LANCZOS, reducing_gap=3.0)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            img.save(tmp, format="JPEG", quality=quality, subsampling=0, optimize=True)
            os.replace(tmp, dst)  # atomic: a crash never leaves a half-written image
        row.update(status="written", out_w=new_size[0], out_h=new_size[1], out_bytes=dst.stat().st_size)
    except Exception as err:  # recorded and reported, never skipped silently
        row.update(status="failed", error=f"{type(err).__name__}: {err}")
    return row


def verify_one(out_root, rel_path, short_side, src_w, src_h):
    """Reopen an output image and check it is a decodable RGB JPEG of the right size."""
    problems = []
    try:
        with Image.open(out_root / rel_path) as img:
            img.load()
            w, h = img.size
            if img.format != "JPEG":
                problems.append(f"format {img.format}")
            if img.mode != "RGB":
                problems.append(f"mode {img.mode}")
        expected = target_size(int(src_w), int(src_h), short_side)
        if abs(w - expected[0]) > 1 or abs(h - expected[1]) > 1:
            problems.append(f"size {w}x{h}, expected {expected[0]}x{expected[1]}")
        if abs(w / h - src_w / src_h) > 0.01 * (src_w / src_h):
            problems.append("aspect ratio changed by more than 1%")
    except Exception as err:
        problems.append(f"{type(err).__name__}: {err}")
    return "; ".join(problems) or None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip() or None
    except Exception:
        return None


def before_after_figure(src_root, out_root, manifest, path, seed, n=4):
    ok = manifest[manifest["status"] != "failed"]
    picks = ok.sample(min(n, len(ok)), random_state=seed)["rel_path"].tolist()
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 2, figsize=(10, 3.6 * len(picks)), squeeze=False)
    for (ax_src, ax_out), rel in zip(axes, picks):
        for ax, root, label in [(ax_src, src_root, "original"), (ax_out, out_root, "resized")]:
            with Image.open(root / rel) as img:
                size = img.size
                thumb = img.convert("RGB")
                thumb.thumbnail((512, 512))
                ax.imshow(thumb)
            ax.set_title(f"{label}: {rel}\n{size[0]}x{size[1]}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", help="original dataset folder (default: auto-detect under /kaggle/input)")
    p.add_argument("--out", help="output folder (default: /kaggle/working/phototriage-256)")
    p.add_argument("--size", type=int, default=256, help="target short side in px (default 256)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    p.add_argument("--limit", type=int, help="process only N random images (trial run)")
    p.add_argument("--overwrite", action="store_true", help="redo images that already exist in --out")
    p.add_argument("--no-annotations", action="store_true", help="do not copy pair lists / README / reviews")
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    t0 = time.time()
    src_root, how = resolve_root(args.root)
    default_out = Path("/kaggle/working/phototriage-256") if KAGGLE_INPUT.is_dir() else Path("phototriage-256")
    out_root = (Path(args.out) if args.out else default_out).resolve()
    if out_root == src_root or src_root in out_root.parents or out_root in src_root.parents:
        sys.exit(f"ERROR: --out ({out_root}) must be outside the original dataset ({src_root}).")
    (out_root / REPORT_DIR).mkdir(parents=True, exist_ok=True)

    section("Settings")
    import PIL
    settings = {"source_root": str(src_root), "found_via": how, "output_root": str(out_root),
                "short_side": args.size, "jpeg_quality": args.quality, "jpeg_subsampling": "4:4:4",
                "resample": "LANCZOS (reducing_gap=3.0)", "colour": "RGB (alpha dropped / composited on white)",
                "exif": "orientation applied, metadata not copied", "upscaling": "never",
                "pillow": PIL.__version__, "python": sys.version.split()[0], "git_commit": git_commit(),
                "limit": args.limit}
    for k, v in settings.items():
        log(f"{k:<16} {v}")

    # Inventory of the original dataset (read-only).
    images, others = [], []
    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames.sort()
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), src_root)
            (images if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS else others).append(rel)
    if args.limit and len(images) > args.limit:
        images = sorted(random.Random(args.seed).sample(images, args.limit))
        log(f"TRIAL RUN: only {len(images):,} images. Do not publish this output.")
    log(f"Images to process: {len(images):,} | other files: {len(others):,}")

    section("Resizing")
    previous = {}
    old_manifest = out_root / REPORT_DIR / "manifest.csv"
    if old_manifest.exists() and not args.overwrite:
        previous = pd.read_csv(old_manifest).set_index("rel_path").to_dict("index")
        log(f"Found a previous run's manifest ({len(previous):,} rows); finished images will be kept.")
    rows, n, step = [], len(images), max(1, len(images) // 20)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = pool.map(lambda r: process_one(src_root, out_root, r, args.size, args.quality,
                                              args.overwrite, previous.get(r)), images)
        for i, row in enumerate(jobs, 1):
            rows.append(row)
            if row["status"] == "failed":
                log(f"  FAILED {row['rel_path']}: {row['error']}")
            if i % step == 0 or i == n:
                log(f"  {i:,}/{n:,} ({time.time() - t0:.0f}s)")
    manifest = pd.DataFrame(rows)

    if not args.no_annotations:
        for rel in others:
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_root / rel, dst)
        log(f"Copied {len(others):,} annotation/documentation files unchanged.")

    section("Verification")
    done = manifest[manifest["status"] != "failed"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        manifest.loc[done.index, "verify_problem"] = list(pool.map(
            lambda r: verify_one(out_root, r.rel_path, args.size, r.src_w, r.src_h),
            done.itertuples()))
    expected_files = set(images) | (set() if args.no_annotations else set(others))
    actual_files = {os.path.relpath(os.path.join(d, f), out_root)
                    for d, _, fs in os.walk(out_root) for f in fs
                    if not os.path.relpath(d, out_root).startswith(REPORT_DIR)}
    stray_tmp = sorted(f for f in actual_files if f.endswith(".tmp"))
    checks = {
        "images_in_source": len(images),
        "written": int((manifest["status"] == "written").sum()),
        "kept_existing": int((manifest["status"] == "kept_existing").sum()),
        "failed": int((manifest["status"] == "failed").sum()),
        "verify_problems": int(manifest.get("verify_problem", pd.Series(dtype=object)).notna().sum()),
        "upscale_skipped(short side < size)": int(manifest["upscale_skipped"].sum()),
        "alpha_composited_on_white": int(manifest["alpha_composited"].sum()),
        "missing_outputs": len(expected_files - actual_files),
        "unexpected_files_in_output": len(actual_files - expected_files),
        "leftover_tmp_files": len(stray_tmp),
        "output_short_side": sorted(manifest[["out_w", "out_h"]].min(axis=1).dropna().astype(int).unique().tolist())[:5],
        "output_size_MB": round(manifest["out_bytes"].sum() / 1024**2, 1),
    }
    checks["passed"] = (checks["failed"] == 0 and checks["verify_problems"] == 0
                        and checks["missing_outputs"] == 0 and checks["leftover_tmp_files"] == 0)
    for k, v in checks.items():
        log(f"{k:<38} {v}")
    bad = manifest[manifest.get("verify_problem", pd.Series(dtype=object)).notna() | (manifest["status"] == "failed")]
    for _, r in bad.head(20).iterrows():
        log(f"  PROBLEM {r['rel_path']}: {r['error'] or r['verify_problem']}")

    report = out_root / REPORT_DIR
    manifest.to_csv(report / "manifest.csv", index=False)
    try:
        before_after_figure(src_root, out_root, manifest, report / "before_after.png", args.seed)
    except Exception as err:
        log(f"WARNING: could not draw before/after figure: {err}")
    with open(report / "preprocessing.json", "w") as f:
        json.dump({"settings": settings, "checks": checks, "runtime_seconds": round(time.time() - t0, 1)},
                  f, indent=2, default=str)

    section("Done")
    log(f"Output: {out_root}  ({time.time() - t0:.0f}s)")
    log(f"Report: {report}/manifest.csv, preprocessing.json, before_after.png")
    if not checks["passed"]:
        sys.exit("VERIFICATION FAILED: do not publish this output. See the problems above.")
    if args.limit:
        log("Trial run finished. Run again without --limit for the full dataset.")
    else:
        log("Verification passed. Next: Save Version, then create the 'phototriage-256' dataset "
            "from this notebook's output.")


if __name__ == "__main__":
    main()
