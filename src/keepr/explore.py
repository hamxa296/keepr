"""Read-only exploration of the Phototriage dataset (script version of notebooks/01_dataset_exploration).

Run on Kaggle through the launcher notebook:

    python -m keepr.explore

or locally:

    python -m keepr.explore --root data/raw/phototriage --out data/exploration

It never writes inside the dataset. Everything goes to --out:
    summary.json            all headline numbers (also printed at the end)
    image_metadata.csv      one row per image: format, mode, size, EXIF, alpha, decode errors
    unreadable_images.csv   only if some images fail to decode
    exact_duplicates.csv    byte-identical image files (SHA-256)
    review_pair_votes.csv   raw rater votes from the review JSON files, counted per pair
    figures/*.png           sample grid, dimension histograms, series sizes
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on Kaggle script runs; figures are saved as PNG
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
EXT_TO_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".gif": "GIF",
                 ".tif": "TIFF", ".tiff": "TIFF", ".webp": "WEBP"}
GRAYSCALE_MODES = {"1", "L", "LA", "I", "I;16", "I;16B", "I;16L", "F"}
KAGGLE_INPUT = Path("/kaggle/input")
TARGET_SIZE = 256
SMALL_FILE_BYTES = 10 * 1024
SMALL_SIDE_PX = 64
NAME_KEY = re.compile(r"(\d+)[-_](\d+)\.[A-Za-z]+$")   # "000001-01.JPG" or "1-1.JPG"
PAIRLIST_COLUMNS = {   # from the dataset's own README.txt
    6: ["series_id", "photo1", "photo2", "pref_ratio_1_over_2", "rank1", "rank2"],
    3: ["series_id", "photo1", "photo2"],
}


# ----------------------------------------------------------------------------- helpers
def log(msg=""):
    print(msg, flush=True)


def section(title):
    log("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def name_key(name):
    """(series, index) from an image file name, or None."""
    m = NAME_KEY.search(str(name))
    return (int(m.group(1)), int(m.group(2))) if m else None


def find_repo_root(start):
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").is_file() and (folder / "src" / "keepr").is_dir():
            return folder
    return None


def resolve_root(arg_root):
    """--root, else $KEEPR_DATASET_ROOT, else the only dataset under /kaggle/input, else data/raw/phototriage.
    Then step down through wrapper folders that contain only one sub-folder
    (Kaggle mounts datasets as /kaggle/input/datasets/<owner>/<slug>/)."""
    if arg_root:
        root, how = Path(arg_root), "--root"
    elif os.environ.get("KEEPR_DATASET_ROOT"):
        root, how = Path(os.environ["KEEPR_DATASET_ROOT"]), "KEEPR_DATASET_ROOT"
    elif KAGGLE_INPUT.is_dir():
        top = sorted(p for p in KAGGLE_INPUT.iterdir() if p.is_dir())
        if len(top) != 1:
            sys.exit(f"ERROR: {len(top)} folders under {KAGGLE_INPUT}: {[p.name for p in top]}. "
                     "Pass --root /kaggle/input/... to choose the Phototriage dataset.")
        root, how = top[0], "only folder under /kaggle/input"
    else:
        repo = find_repo_root(Path.cwd().resolve())
        root, how = (repo / "data" / "raw" / "phototriage") if repo else Path("."), "local default"
    root = root.resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: dataset root does not exist: {root}")
    while True:
        children = [p for p in root.iterdir() if not p.name.startswith(".")]
        if len(children) == 1 and children[0].is_dir():
            root = children[0]
            how += f" -> {root.name}/"
        else:
            return root, how


def default_out():
    if KAGGLE_INPUT.is_dir():
        return Path("/kaggle/working/exploration")
    repo = find_repo_root(Path.cwd().resolve())
    return (repo / "data" / "exploration") if repo else Path("exploration_outputs")


def stats(series):
    s = pd.Series(series).dropna()
    if s.empty:
        return None
    return {"min": float(s.min()), "median": float(s.median()), "mean": round(float(s.mean()), 2),
            "max": float(s.max())}


# ----------------------------------------------------------------------------- B. structure
def build_inventory(root):
    rows, errors = [], []
    for dirpath, dirnames, filenames in os.walk(root, onerror=errors.append):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, root)
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            try:
                size = os.stat(full).st_size
            except OSError:
                size = np.nan
            rows.append({"rel_path": os.path.relpath(full, root), "rel_dir": rel_dir, "name": name,
                         "ext": os.path.splitext(name)[1].lower(), "size_bytes": size})
    for err in errors:
        log(f"WARNING: could not list folder: {err}")
    inv = pd.DataFrame(rows)
    if inv.empty:
        sys.exit(f"ERROR: no files under {root}")
    inv["is_image"] = inv["ext"].isin(IMAGE_EXTENSIONS)
    return inv


def print_tree(inv, max_depth=3):
    """Folder tree with file counts, from the inventory (no extra disk reads)."""
    counts = collections.Counter()
    for d in inv["rel_dir"]:
        parts = [] if d == "." else d.split(os.sep)
        for depth in range(len(parts) + 1):
            counts[tuple(parts[:depth])] += 1
    for key in sorted(counts):
        if len(key) <= max_depth:
            log("    " * len(key) + (key[-1] + "/" if key else "./") + f"  ({counts[key]:,} files)")
    top_files = inv[inv["rel_dir"] != "."].groupby("rel_dir").size()
    loose = inv[~inv["is_image"]]
    log(f"Non-image files ({len(loose):,}), by folder:")
    for d, g in loose.groupby("rel_dir"):
        names = ", ".join(g["name"].head(6)) + (f", ... (+{len(g) - 6})" if len(g) > 6 else "")
        log(f"    {d}/: {names}")
    return top_files


# ----------------------------------------------------------------------------- C. images
def read_image_info(root, rel_path, full_decode):
    info = {"rel_path": rel_path, "ok": False, "error": None, "warning": None, "format": None,
            "mode": None, "width": np.nan, "height": np.nan, "exif_orientation": np.nan,
            "n_frames": np.nan, "alpha_min": np.nan}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(root / rel_path) as img:
                info.update(format=img.format, mode=img.mode, width=img.size[0], height=img.size[1],
                            n_frames=getattr(img, "n_frames", 1))
                try:
                    info["exif_orientation"] = img.getexif().get(0x0112) or np.nan
                except Exception as err:
                    info["warning"] = f"EXIF unreadable: {err}"
                if full_decode:
                    img.load()
                    if "A" in img.getbands():
                        info["alpha_min"] = img.getchannel("A").getextrema()[0]
            caught = [w for w in caught if not issubclass(w.category, DeprecationWarning)]
            if caught:
                msg = "; ".join(f"{w.category.__name__}: {w.message}" for w in caught)
                info["warning"] = f"{info['warning']}; {msg}" if info["warning"] else msg
        info["ok"] = True
    except UnidentifiedImageError as err:
        info["error"] = f"UnidentifiedImageError: {err}"
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as err:
        info["error"] = f"{type(err).__name__}: {err}"
    except Exception as err:  # reported, never swallowed
        info["error"] = f"Unexpected {type(err).__name__}: {err}"
    return info


def scan_images(root, rel_paths, full_decode, workers, cache_file, recompute):
    if cache_file.exists() and not recompute:
        log(f"Using cached scan {cache_file} (pass --recompute to redo)")
        return pd.read_csv(cache_file)
    log(f"Scanning {len(rel_paths):,} images with {workers} threads (full decode: {full_decode}) ...")
    t0, results, n = time.time(), [], len(rel_paths)
    step = max(1, n // 10)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, info in enumerate(pool.map(lambda p: read_image_info(root, p, full_decode), rel_paths), 1):
            results.append(info)
            if i % step == 0 or i == n:
                log(f"  {i:,}/{n:,} ({time.time() - t0:.0f}s)")
    meta = pd.DataFrame(results)
    meta.to_csv(cache_file, index=False)
    return meta


def colour_group(mode):
    if not isinstance(mode, str):
        return None
    if mode in GRAYSCALE_MODES:
        return "grayscale"
    if mode in {"RGBA", "RGBa"}:
        return "RGBA"
    return mode  # RGB, P, CMYK, ...


def image_section(meta, images):
    ok = meta[meta["ok"]].copy()
    w, h = ok["width"].astype(float), ok["height"].astype(float)
    short, long_ = np.minimum(w, h), np.maximum(w, h)
    rotated = ok["exif_orientation"].isin([5, 6, 7, 8])
    aspect = np.where(rotated, h / w, w / h)
    shape = np.select([aspect > 1.01, aspect < 0.99], ["landscape", "portrait"], "square")
    sizes = (w.astype(int).astype(str) + "x" + h.astype(int).astype(str)).value_counts()
    expected = ok["name"].map(lambda n: EXT_TO_FORMAT.get(os.path.splitext(n)[1].lower()))
    with_alpha = ok[ok["alpha_min"].notna()]
    out = {
        "images_scanned": int(len(meta)),
        "readable": int(len(ok)),
        "unreadable": int((~meta["ok"]).sum()),
        "with_warnings": int(ok["warning"].notna().sum()),
        "formats": {k: int(v) for k, v in ok["format"].value_counts().items()},
        "colour_modes": {k: int(v) for k, v in ok["mode"].map(colour_group).value_counts().items()},
        "format_extension_mismatch": int((expected.notna() & (expected != ok["format"])).sum()),
        "with_alpha_channel": int(len(with_alpha)),
        "alpha_not_fully_opaque": int((with_alpha["alpha_min"] < 255).sum()),
        "exif_rotated": int(rotated.sum()),
        "width_px": stats(w), "height_px": stats(h), "short_side_px": stats(short),
        "long_side_px": stats(long_), "aspect_ratio": stats(pd.Series(aspect).round(3)),
        "short_side_below_256": int((short < TARGET_SIZE).sum()),
        "shape_counts": {k: int(v) for k, v in collections.Counter(shape.tolist()).items()},
        "distinct_sizes": int(sizes.size),
        "top_sizes": {k: int(v) for k, v in sizes.head(8).items()},
        "multi_frame": int((ok["n_frames"].fillna(1) > 1).sum()),
    }
    for k in ["formats", "colour_modes", "format_extension_mismatch", "with_alpha_channel",
              "alpha_not_fully_opaque", "exif_rotated", "width_px", "height_px", "short_side_px",
              "long_side_px", "aspect_ratio", "short_side_below_256", "shape_counts", "top_sizes"]:
        log(f"{k:<28} {out[k]}")
    return out, ok, short, aspect


def save_figures(root, ok, short, aspect, images, fig_dir, seed, n_sample=12):
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Sample grid, round-robin over folders, one image in memory at a time.
    rng = random.Random(seed)
    groups = {d: g["rel_path"].sample(frac=1, random_state=seed).tolist() for d, g in ok.groupby("rel_dir")}
    order = list(groups)
    rng.shuffle(order)
    picked = []
    while len(picked) < n_sample and any(groups.values()):
        for d in order:
            if groups[d] and len(picked) < n_sample:
                picked.append(groups[d].pop())
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, rel in zip(axes.ravel(), picked):
        row = ok.loc[ok["rel_path"] == rel].iloc[0]
        try:
            with Image.open(root / rel) as img:
                img.draft("RGB", (512, 512))
                img = ImageOps.exif_transpose(img)
                img.thumbnail((512, 512))
                ax.imshow(img.convert("RGB"))
        except Exception as err:
            ax.text(0.5, 0.5, f"could not display\n{type(err).__name__}", ha="center")
        ax.set_title(f"{row['name']}\n{int(row['width'])}x{int(row['height'])} {row['format']} {row['mode']}",
                     fontsize=9)
    fig.suptitle(f"Random sample (seed {seed})")
    fig.tight_layout()
    fig.savefig(fig_dir / "sample_grid.png", dpi=80)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(ok["width"], bins=50, color="steelblue"); axes[0, 0].set_title("width (px)")
    axes[0, 1].hist(ok["height"], bins=50, color="seagreen"); axes[0, 1].set_title("height (px)")
    axes[1, 0].hist(np.clip(aspect, 0.2, 5), bins=60, color="slateblue")
    axes[1, 0].set_title("aspect ratio (w/h)")
    axes[1, 1].hist(short, bins=50, color="darkorange")
    axes[1, 1].axvline(TARGET_SIZE, color="red", label=f"{TARGET_SIZE}px")
    axes[1, 1].set_title("short side (px)"); axes[1, 1].legend()
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "dimensions.png", dpi=80)
    plt.close(fig)

    per_series = images.groupby("series").size().value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(per_series.index.astype(str), per_series.values, color="darkorange")
    ax.set_xlabel("photos in series"); ax.set_ylabel("series"); ax.set_title("Series sizes")
    fig.tight_layout()
    fig.savefig(fig_dir / "series_sizes.png", dpi=80)
    plt.close(fig)
    log(f"Figures saved to {fig_dir}")


# ----------------------------------------------------------------------------- D. quality
def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def find_duplicates(root, images, workers):
    same_size = images[images.duplicated("size_bytes", keep=False) & images["size_bytes"].gt(0)].copy()
    log(f"Hashing {len(same_size):,} images that share a file size with another image ...")

    def safe_hash(rel):
        try:
            return sha256_of(root / rel)
        except OSError as err:
            log(f"WARNING: could not hash {rel}: {err}")
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        same_size["sha256"] = list(pool.map(safe_hash, same_size["rel_path"]))
    dups = same_size[same_size["sha256"].notna() & same_size.duplicated("sha256", keep=False)]
    return dups.sort_values(["sha256", "rel_path"])[["sha256", "rel_path", "series", "index", "size_bytes"]]


# ----------------------------------------------------------------------------- E. Phototriage annotations
def find_one(inv, name):
    hits = inv.loc[inv["name"] == name, "rel_path"].tolist()
    if len(hits) > 1:
        log(f"WARNING: several files named {name}: {hits}; using the first")
    return hits[0] if hits else None


def load_pairlist(root, rel):
    df = pd.read_csv(root / rel, sep=r"\s+", header=None)
    if df.shape[1] not in PAIRLIST_COLUMNS:
        raise ValueError(f"{rel}: unexpected {df.shape[1]} columns")
    df.columns = PAIRLIST_COLUMNS[df.shape[1]]
    return df


def load_series_mat(root, rel):
    import scipy.io  # preinstalled on Kaggle
    data = scipy.io.loadmat(root / rel, squeeze_me=True)
    variables = {k: v for k, v in data.items() if not k.startswith("__")}
    out = {}
    for name, value in variables.items():
        arr = np.asarray(value)
        fields = list(arr.dtype.names or [])
        out[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "fields": fields}
        if fields and arr.size:
            first = arr.ravel()[0]
            out[name]["first_record"] = {f: np.asarray(first[f]).tolist() for f in fields}
            out[name]["series_ids"] = sorted(int(np.asarray(r[fields[0]])) for r in arr.ravel())
        log(f"  .mat variable '{name}': shape {arr.shape}, fields {fields}")
        if "first_record" in out[name]:
            log(f"    first record: {out[name]['first_record']}")
    return out


def load_reviews(root, review_files):
    """One row per rater vote. Pair key uses the smaller photo index first."""
    rows, bad = [], []
    for rel in review_files:
        try:
            with open(root / rel, encoding="utf-8") as f:
                reviews = json.load(f)["reviews"]
        except (OSError, ValueError, KeyError) as err:
            bad.append({"file": rel, "error": f"{type(err).__name__}: {err}"})
            continue
        file_series = int(Path(rel).stem)
        for r in reviews:
            k1, k2 = name_key(r.get("compareFile1")), name_key(r.get("compareFile2"))
            if not k1 or not k2:
                bad.append({"file": rel, "error": f"unparseable names {r.get('compareFile1')}, {r.get('compareFile2')}"})
                continue
            rows.append({"file_series": file_series, "series": k1[0], "series2": k2[0],
                         "file1": k1[1], "file2": k2[1],
                         "id1": r.get("compareID1"), "id2": r.get("compareID2"),
                         "choice": r.get("userChoice")})
    return pd.DataFrame(rows), pd.DataFrame(bad)


def phototriage_checks(root, inv, images, dups, out_dir):
    names = ["train_pairlist.txt", "val_pairlist.txt", "test_pairlist.txt"]
    paths = {n.split("_")[0]: find_one(inv, n) for n in names}
    if not any(paths.values()):
        log("No Phototriage pair lists found; skipping annotation checks.")
        return {}
    res = {}
    pairs = {split: load_pairlist(root, rel) for split, rel in paths.items() if rel}
    series_on_disk = set(images["series"].dropna().astype(int))
    photos = images.groupby("series").size()
    image_keys = set(zip(images["series"], images["index"]))

    log("Pair lists:")
    split_series = {}
    for split, df in pairs.items():
        split_series[split] = set(df["series_id"])
        missing = sum((s, p) not in image_keys for s, a, b in df[["series_id", "photo1", "photo2"]].values
                      for p in (a, b))
        info = {"pairs": int(len(df)), "series": len(split_series[split]),
                "columns": list(df.columns), "image_refs_missing_on_disk": int(missing),
                "photo1_lt_photo2_always": bool((df["photo1"] < df["photo2"]).all())}
        if "pref_ratio_1_over_2" in df:
            r = df["pref_ratio_1_over_2"]
            info["pref_ratio"] = stats(r)
            info["high_agreement_pairs(>0.7 or <0.3)"] = int(((r > 0.7) | (r < 0.3)).sum())
            # rank 1 = best: the photo with the better (smaller) rank should be favoured by the ratio
            decided = df[r != 0.5]
            agree = ((decided["pref_ratio_1_over_2"] > 0.5) == (decided["rank1"] < decided["rank2"])).mean()
            info["ratio_agrees_with_ranks"] = round(float(agree), 4)
        res[f"pairlist_{split}"] = info
        log(f"  {split:<5} {info}")

    overlaps = {f"{a}&{b}": len(split_series[a] & split_series[b])
                for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
                if a in split_series and b in split_series}
    paired = set().union(*split_series.values())
    unpaired = series_on_disk - paired
    res["split_series_overlaps"] = overlaps
    res["series_without_pairs"] = len(unpaired)
    res["photos_per_unpaired_series"] = {int(k): int(v) for k, v in
                                         photos[sorted(unpaired)].value_counts().sort_index().items()} if unpaired else {}
    res["series_in_pairlists_not_on_disk"] = len(paired - series_on_disk)
    log(f"Series overlaps between splits: {overlaps}")
    log(f"Series with images but no pairs: {len(unpaired)}; photos per such series: {res['photos_per_unpaired_series']}")

    # Duplicates: identical images inside one pair, and duplicates across series/splits.
    if len(dups):
        where = {s: [k for k, v in split_series.items() if s in v] for s in dups["series"].unique()}
        groups = []
        for h, g in dups.groupby("sha256"):
            groups.append({"files": g["rel_path"].tolist(),
                           "splits": sorted({sp for s in g["series"] for sp in where.get(s, [])})})
        res["duplicate_groups"] = groups
        log("Duplicate groups and their splits:")
        for g in groups:
            log(f"  {g}")

    mat_rel = find_one(inv, "train_val_series.mat")
    if mat_rel:
        try:
            mat = load_series_mat(root, mat_rel)
            res["series_mat"] = {k: {kk: vv for kk, vv in v.items() if kk != "series_ids"} for k, v in mat.items()}
            for name, v in mat.items():
                if "series_ids" in v:
                    ids = set(v["series_ids"])
                    tv = split_series.get("train", set()) | split_series.get("val", set())
                    res["series_mat"][name]["n_records"] = len(ids)
                    res["series_mat"][name]["equals_train_plus_val_series"] = ids == tv
                    log(f"  .mat '{name}': {len(ids)} series; equals train+val pair-list series: {ids == tv}")
        except Exception as err:
            res["series_mat"] = {"error": f"{type(err).__name__}: {err}"}
            log(f"WARNING: could not read {mat_rel}: {err}")

    review_files = inv.loc[(inv["ext"] == ".json") & inv["rel_dir"].str.contains("review"), "rel_path"].tolist()
    if review_files:
        log(f"Parsing {len(review_files):,} review files ...")
        votes, bad = load_reviews(root, review_files)
        file_series = {int(Path(p).stem) for p in review_files}
        tv = split_series.get("train", set()) | split_series.get("val", set())
        extra = file_series - tv
        rv = {
            "files": len(review_files), "unreadable_or_bad_rows": int(len(bad)), "votes": int(len(votes)),
            "series_with_review_file": len(file_series),
            "review_series_not_in_train_val": len(extra),
            "of_which_in_test_pairlist": len(extra & split_series.get("test", set())),
            "of_which_series_without_pairs": len(extra & unpaired),
            "photos_per_extra_review_series": {int(k): int(v) for k, v in
                                               photos.reindex(sorted(extra)).value_counts(dropna=False).sort_index().items()},
            "train_val_series_without_review_file": len(tv - file_series),
        }
        if len(bad):
            bad.to_csv(out_dir / "review_problems.csv", index=False)
        if len(votes):
            votes["refs_missing"] = [((s, a) not in image_keys) + ((s2, b) not in image_keys)
                                     for s, s2, a, b in votes[["series", "series2", "file1", "file2"]].values]
            rv["image_refs_missing_on_disk"] = int(votes["refs_missing"].sum())
            rv["votes_where_name_series_differs_from_file"] = int((votes["series"] != votes["file_series"]).sum())
            rv["compareID_equals_file_index_minus_1"] = round(float(
                ((votes["id1"] == votes["file1"] - 1) & (votes["id2"] == votes["file2"] - 1)).mean()), 4)
            rv["choice_values"] = {str(k): int(v) for k, v in votes["choice"].value_counts().items()}
            # Count votes per unordered pair under the assumption LEFT = compareFile1.
            v = votes[votes["choice"].isin(["LEFT", "RIGHT"])].copy()
            v["chosen"] = np.where(v["choice"] == "LEFT", v["file1"], v["file2"])
            v["photo1"] = v[["file1", "file2"]].min(axis=1)
            v["photo2"] = v[["file1", "file2"]].max(axis=1)
            agg = (v.assign(for1=v["chosen"] == v["photo1"])
                   .groupby(["series", "photo1", "photo2"])
                   .agg(n_votes=("for1", "size"), votes_for_photo1=("for1", "sum")).reset_index())
            agg["raw_frac_photo1"] = agg["votes_for_photo1"] / agg["n_votes"]
            agg.to_csv(out_dir / "review_pair_votes.csv", index=False)
            rv["pairs_with_votes"] = int(len(agg))
            rv["n_votes_per_pair"] = stats(agg["n_votes"])
            labelled = pd.concat([pairs[s] for s in ("train", "val") if s in pairs and
                                  "pref_ratio_1_over_2" in pairs[s]])
            m = labelled.merge(agg, left_on=["series_id", "photo1", "photo2"],
                               right_on=["series", "photo1", "photo2"], how="left")
            rv["pairlist_pairs_without_votes"] = int(m["n_votes"].isna().sum())
            m = m.dropna(subset=["n_votes"])
            decided = m[(m["raw_frac_photo1"] != 0.5) & (m["pref_ratio_1_over_2"] != 0.5)]
            same_dir = ((decided["raw_frac_photo1"] > 0.5) == (decided["pref_ratio_1_over_2"] > 0.5)).mean()
            rv["direction_check"] = {
                "pairs_compared": int(len(decided)),
                "agreement_if_LEFT_means_compareFile1": round(float(same_dir), 4),
                "agreement_if_LEFT_means_compareFile2": round(float(1 - same_dir), 4),
                "corr_raw_frac_vs_ratio(LEFT=file1)": round(float(m["raw_frac_photo1"].corr(m["pref_ratio_1_over_2"])), 4),
                "mean_abs_diff_raw_vs_ratio(LEFT=file1)": round(float((m["raw_frac_photo1"] - m["pref_ratio_1_over_2"]).abs().mean()), 4),
            }
        res["reviews"] = rv
        log("Reviews:")
        for k, val in rv.items():
            log(f"  {k:<44} {val}")
    return res


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", help="dataset folder (default: auto-detect under /kaggle/input)")
    p.add_argument("--out", help="output folder (default: /kaggle/working/exploration on Kaggle)")
    p.add_argument("--max-images", type=int, help="scan only a random subset (quick trial)")
    p.add_argument("--no-decode", action="store_true", help="read headers only (faster, misses truncated files)")
    p.add_argument("--no-hash", action="store_true", help="skip the SHA-256 duplicate check")
    p.add_argument("--recompute", action="store_true", help="ignore the cached image scan")
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    t_start = time.time()
    root, how = resolve_root(args.root)
    out_dir = Path(args.out).resolve() if args.out else default_out().resolve()
    if out_dir == root or root in out_dir.parents:
        sys.exit(f"ERROR: --out ({out_dir}) is inside the dataset ({root}).")
    out_dir.mkdir(parents=True, exist_ok=True)

    section("A. Environment")
    import PIL
    log(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | "
        f"Pillow {PIL.__version__} | CPU cores {os.cpu_count()} | Kaggle {KAGGLE_INPUT.is_dir()}")
    log(f"Dataset root: {root}  (via {how})")
    log(f"Output dir:   {out_dir}")

    section("B. Structure")
    inv = build_inventory(root)
    print_tree(inv)
    images = inv[inv["is_image"]].copy()
    keys = images["name"].map(name_key)
    images["series"] = keys.map(lambda k: k[0] if k else np.nan)
    images["index"] = keys.map(lambda k: k[1] if k else np.nan)
    per_series = images.groupby("series").size()
    structure = {
        "total_files": int(len(inv)), "total_size_GB": round(float(inv["size_bytes"].sum()) / 1024**3, 2),
        "images": int(len(images)), "image_folders": {d: int(n) for d, n in images.groupby("rel_dir").size().items()},
        "extensions": {k: int(v) for k, v in inv["ext"].value_counts().items()},
        "names_matching_series-index": round(float(keys.notna().mean()), 4),
        "series": int(per_series.size), "photos_per_series": stats(per_series),
        "series_size_counts": {int(k): int(v) for k, v in per_series.value_counts().sort_index().items()},
        "series_in_more_than_one_folder": int((images.groupby("series")["rel_dir"].nunique() > 1).sum()),
    }
    for k, v in structure.items():
        log(f"{k:<34} {v}")

    section("C. Images")
    rel_paths = images["rel_path"].tolist()
    if args.max_images and len(rel_paths) > args.max_images:
        rel_paths = random.Random(args.seed).sample(rel_paths, args.max_images)
        log(f"NOTE: scanning a random subset of {len(rel_paths):,} images")
    key = hashlib.md5(json.dumps(["v2", str(root), len(images), len(rel_paths),
                                  not args.no_decode, args.seed]).encode()).hexdigest()[:10]
    meta = scan_images(root, rel_paths, not args.no_decode, args.workers,
                       out_dir / f"image_scan_cache_{key}.csv", args.recompute)
    meta = meta.merge(images[["rel_path", "rel_dir", "name", "size_bytes", "series", "index"]], on="rel_path")
    meta.to_csv(out_dir / "image_metadata.csv", index=False)
    img_stats, ok, short, aspect = image_section(meta, images)
    save_figures(root, ok, short, aspect, images, out_dir / "figures", args.seed)

    section("D. Data quality")
    bad = meta[~meta["ok"]]
    if len(bad):
        bad.to_csv(out_dir / "unreadable_images.csv", index=False)
        log(f"Unreadable images: {len(bad)} (listed in unreadable_images.csv)")
        for _, r in bad.head(10).iterrows():
            log(f"  {r['rel_path']}: {r['error']}")
    quality = {
        "unreadable": int(len(bad)),
        "zero_byte_files": int((inv["size_bytes"] == 0).sum()),
        "unstatable_files": int(inv["size_bytes"].isna().sum()),
        "image_files_under_10KB": int(((images["size_bytes"] > 0) & (images["size_bytes"] < SMALL_FILE_BYTES)).sum()),
        f"short_side_under_{SMALL_SIDE_PX}px": int((short < SMALL_SIDE_PX).sum()),
    }
    dups = pd.DataFrame(columns=["sha256", "rel_path", "series", "index", "size_bytes"])
    if not args.no_hash:
        dups = find_duplicates(root, images, args.workers)
        dups.to_csv(out_dir / "exact_duplicates.csv", index=False)
        quality["exact_duplicate_groups"] = int(dups["sha256"].nunique())
        quality["duplicate_groups_across_series"] = int((dups.groupby("sha256")["series"].nunique() > 1).sum())
        for h, g in dups.groupby("sha256"):
            log(f"  duplicate: {', '.join(g['rel_path'])}")
    for k, v in quality.items():
        log(f"{k:<34} {v}")

    section("E. Annotations (Phototriage format, from the dataset README)")
    annotations = phototriage_checks(root, inv, images, dups, out_dir)

    summary = {"dataset_root": str(root), "full_decode": not args.no_decode,
               "subset": len(rel_paths) < len(images), "structure": structure, "images": img_stats,
               "quality": quality, "annotations": annotations,
               "runtime_seconds": round(time.time() - t_start, 1)}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    section("Done")
    log(f"Summary written to {out_dir / 'summary.json'} ({summary['runtime_seconds']}s)")


if __name__ == "__main__":
    main()
