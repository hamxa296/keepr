"""Turn the GoPro deblurring dataset into the burst layout score_bursts.py reads.

    python scripts/gopro_to_bursts.py --src data --dst data/gopro_bursts

Every folder under --src that has blur/ and sharp/ subfolders (e.g. GOPR0384_11_00) is one scene.
Each frame becomes one 2-shot burst: the sharp frame is the keeper (BEST_), the blurred one is the
loser. Files are written as JPEG (quality 95) because score_bursts.py only reads *.jpg.
Originals are only read, never changed. blur_gamma/ is ignored (we use the standard blur/ split).
"""
import argparse
from pathlib import Path

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="folder holding the GOPR... scene folders (or one scene folder)")
ap.add_argument("--dst", required=True, help="output root for burst_* folders")
ap.add_argument("--quality", type=int, default=95)
a = ap.parse_args()

src, dst = Path(a.src), Path(a.dst)
scenes = [src] if (src / "blur").is_dir() else sorted(p.parent for p in src.glob("*/blur") if (p.parent / "sharp").is_dir())
if not scenes:
    raise SystemExit(f"no scene folders with blur/ and sharp/ under {src}")


def save_jpg(img_path: Path, out: Path):
    with Image.open(img_path) as im:
        im.convert("RGB").save(out, "JPEG", quality=a.quality)


n, missing = 0, 0
for scene in scenes:
    for blur in sorted((scene / "blur").glob("*.png")):
        sharp = scene / "sharp" / blur.name
        if not sharp.exists():
            missing += 1
            continue
        b = dst / f"burst_{scene.name}_{blur.stem}"
        b.mkdir(parents=True, exist_ok=True)
        save_jpg(sharp, b / f"BEST_{blur.stem}_sharp.jpg")
        save_jpg(blur, b / f"{blur.stem}_blur.jpg")
        n += 1
    print(f"{scene.name}: done")
print(f"{n} bursts written to {dst} ({len(scenes)} scenes; {missing} blur frames without a sharp match skipped)")
