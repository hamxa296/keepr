"""VLM teacher probe: P(A better) in both image orders, written to teacher/<model>.csv.

Two subcommands (run from the repo root, e.g. through the Kaggle launcher):

    # 1. Ask the VLM about each pair, in both orders (GPU; T4 x2 for 7B in fp16)
    python -m keepr.teacher label --pairs data/processed/pairs.csv --image-root $DATA \
        --split val --limit 500 --out teacher/qwen7b.csv

    # 2. Score the teacher against the human votes (CPU, seconds)
    python -m keepr.teacher report --teacher teacher/qwen7b.csv --pairs data/processed/pairs.csv

How a pair is scored (roadmap, Method): the model sees "Photo A" and "Photo B" and is asked which
one most people would keep. We do not generate text; we read the next-token logits of the answer
letters "A" and "B" and renormalise them, so P(A) + P(B) = 1. Every pair is asked twice:
    p_ab = P(img_a better) with img_a shown first  (= P("A"))
    p_ba = P(img_a better) with img_b shown first  (= P("B"), because img_a is now "Photo B")
Averaging the two cancels position bias; disagreement between them is the flip test.

Output columns (docs/file_contracts.md): pair_id, p_ab, p_ba, seconds, plus mass_ab / mass_ba =
the share of next-token probability that landed on "A" or "B" at all (low = the model wanted to
answer something else; such pairs are untrustworthy). The file is appended to after every pair,
so a crashed or timed-out session resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

PROMPT = ("These are two photos of the same scene, taken moments apart. "
          "Which one would most people keep? Answer with a single letter: A or B.")
OUT_COLUMNS = ["pair_id", "p_ab", "p_ba", "seconds", "mass_ab", "mass_ba"]


# ----------------------------------------------------------------------------- teacher maths
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def teacher_logit(p_ab, p_ba):
    """Order-averaged teacher log-odds that img_a is better. If the VLM adds a fixed bonus b to
    whichever photo it sees first (logit p_ab = d + b, logit p_ba = d - b), the average is exactly d,
    so position bias cancels. Same verdicts as averaging probabilities, but it keeps the scale."""
    return (_logit(p_ab) + _logit(p_ba)) / 2


def teacher_prob(p_ab, p_ba, temperature=1.0):
    """Order-averaged, temperature-calibrated teacher probability that img_a is better."""
    return 1 / (1 + np.exp(-teacher_logit(p_ab, p_ba) / temperature))


def fit_temperature(p_ab, p_ba, vote_frac):
    """T minimising soft BCE between sigmoid(logit / T) and the human vote share (fit on val only)."""
    z, v = teacher_logit(p_ab, p_ba), np.asarray(vote_frac, float)
    grid = np.exp(np.linspace(np.log(0.1), np.log(20), 400))
    nll = [-np.mean(v * np.log(np.clip(q, 1e-6, 1)) + (1 - v) * np.log(np.clip(1 - q, 1e-6, 1)))
           for q in (1 / (1 + np.exp(-z / t)) for t in grid)]
    return float(grid[int(np.argmin(nll))])


def teacher_confidence(p):
    """w = 1 - H(p) / log 2 (LEAF): 0 for a 50/50 teacher, 1 for a certain one."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return 1 - h / math.log(2)


def load_teacher(path, min_conf=0.0, min_mass=0.0, temperature=1.0, weighting="entropy"):
    """pair_id -> (p_teacher, weight). weighting="entropy" uses w = 1 - H(p)/log 2 (LEAF);
    "none" gives every usable pair w = 1 (the soft target alone carries the uncertainty).
    Pairs below min_conf (on the entropy weight) or min_mass get weight 0."""
    if weighting not in ("entropy", "none"):
        raise SystemExit(f"distill.weighting must be 'entropy' or 'none', not {weighting!r}")
    t = pd.read_csv(path, dtype={"pair_id": str}).dropna(subset=["p_ab", "p_ba"])
    t["p_teacher"] = teacher_prob(t["p_ab"], t["p_ba"], temperature)
    conf = teacher_confidence(t["p_teacher"])
    t["weight"] = conf if weighting == "entropy" else 1.0
    keep = conf >= min_conf
    if "mass_ab" in t and min_mass > 0:
        keep &= (t["mass_ab"] >= min_mass) & (t["mass_ba"] >= min_mass)
    t.loc[~keep, "weight"] = 0.0
    return t[["pair_id", "p_teacher", "weight"]]


# ----------------------------------------------------------------------------- labelling
def load_vlm(model_name, load_4bit, max_pixels):
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelClass
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}  # T4: fp16, no bf16
    if load_4bit:
        from transformers import BitsAndBytesConfig  # needs `pip install bitsandbytes`
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = ModelClass.from_pretrained(model_name, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=64 * 28 * 28, max_pixels=max_pixels)
    ids = []
    for letter in ("A", "B"):
        tok = processor.tokenizer.encode(letter, add_special_tokens=False)
        if len(tok) != 1:
            raise SystemExit(f"answer letter {letter!r} is not a single token for {model_name}: {tok}")
        ids.append(tok[0])
    return model, processor, ids


def ask(model, processor, ids, first, second):
    """P("A") for one ordering, renormalised over the two answer letters, and the raw A+B mass."""
    import torch
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Photo A:"}, {"type": "image"},
        {"type": "text", "text": "Photo B:"}, {"type": "image"},
        {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[first, second], return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    pa, pb = probs[ids[0]].item(), probs[ids[1]].item()
    mass = pa + pb
    return (pa / mass if mass > 0 else 0.5), mass


def cmd_label(args):
    from PIL import Image

    pairs = pd.read_csv(args.pairs, dtype={"pair_id": str})
    pairs = pairs[pairs["split"].isin(args.split.split(","))]
    # Shuffle once with the seed and take the first N, so --limit 20 is a subset of --limit 500
    # and a bigger run resumes on top of a smaller one.
    pairs = pairs.sort_values("pair_id").sample(frac=1, random_state=args.seed)
    if args.limit:
        pairs = pairs.head(args.limit)
    pairs = pairs.reset_index(drop=True)

    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out, dtype={"pair_id": str})["pair_id"])
        print(f"resuming: {len(done)} pairs already in {args.out}", flush=True)
    todo = pairs[~pairs["pair_id"].isin(done)]
    print(f"pairs to label: {len(todo)} (split={args.split}, limit={args.limit})", flush=True)
    if todo.empty:
        return

    model, processor, ids = load_vlm(args.model, args.load_4bit, args.max_pixels)
    print(f"model {args.model} loaded; answer token ids A={ids[0]} B={ids[1]}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    t_start, failures = time.time(), 0
    with open(args.out, "a") as f:
        if new_file:
            f.write(",".join(OUT_COLUMNS) + "\n")
        for k, r in enumerate(todo.itertuples(), 1):
            t0 = time.time()
            try:
                with Image.open(os.path.join(args.image_root, r.img_a)) as ia, \
                        Image.open(os.path.join(args.image_root, r.img_b)) as ib:
                    a, b = ia.convert("RGB"), ib.convert("RGB")
                p_first_ab, mass_ab = ask(model, processor, ids, a, b)   # img_a shown as "A"
                p_first_ba, mass_ba = ask(model, processor, ids, b, a)   # img_b shown as "A"
            except Exception as err:  # reported, not written: a rerun retries the pair
                failures += 1
                print(f"FAILED {r.pair_id}: {type(err).__name__}: {err}", flush=True)
                if failures >= 10 and failures > k // 2:
                    raise SystemExit("more than half of the pairs fail; stopping (see errors above)")
                continue
            p_ab, p_ba = p_first_ab, 1 - p_first_ba
            f.write(f"{r.pair_id},{p_ab:.6f},{p_ba:.6f},{time.time() - t0:.2f},{mass_ab:.4f},{mass_ba:.4f}\n")
            f.flush()
            if k % 10 == 0 or k == len(todo):
                rate = (time.time() - t_start) / k
                print(f"{k}/{len(todo)} pairs, {rate:.1f} s/pair, ~{rate * (len(todo) - k) / 60:.0f} min left",
                      flush=True)
    print(f"done: {args.out} ({failures} failed pairs; rerun the same command to retry them)", flush=True)


# ----------------------------------------------------------------------------- report
def teacher_report(teacher_csv, pairs_csv, min_conf=0.0):
    t = pd.read_csv(teacher_csv, dtype={"pair_id": str})
    pairs = pd.read_csv(pairs_csv, dtype={"pair_id": str})
    m = t.merge(pairs[["pair_id", "label", "vote_frac", "high_agreement", "split"]], on="pair_id", how="inner")
    if m.empty:
        raise SystemExit("no teacher pair_id matches pairs.csv")
    m["p"] = teacher_prob(m["p_ab"], m["p_ba"])
    temp = fit_temperature(m["p_ab"], m["p_ba"], m["vote_frac"])
    m["w"] = teacher_confidence(teacher_prob(m["p_ab"], m["p_ba"], temp))
    pred = (m["p"] > 0.5).astype(int)
    consistent = (m["p_ab"] > 0.5) == (m["p_ba"] > 0.5)
    # Position bias: how often the photo shown FIRST is preferred, whatever it is.
    first_wins = np.concatenate([m["p_ab"] > 0.5, (1 - m["p_ba"]) > 0.5]).mean()

    def acc(mask):
        return round(float((pred[mask] == m["label"][mask]).mean()), 4) if mask.any() else None

    hi = m["high_agreement"].astype(bool)
    rep = {
        "pairs": int(len(m)), "splits": m["split"].value_counts().to_dict(),
        "seconds_per_pair": round(float(t["seconds"].mean()), 2) if "seconds" in t else None,
        "accuracy_all (orders averaged)": acc(np.ones(len(m), bool)),
        "accuracy_high_agreement": acc(hi.values),
        "flip_rate (verdict changes with order)": round(float((~consistent).mean()), 4),
        "first_shown_wins": round(float(first_wins), 4),
        "order_consistent_pairs": int(consistent.sum()),
        "accuracy_order_consistent (gate >= 0.60)": acc(consistent.values),
        "accuracy_order_consistent_high_agreement": acc((consistent & hi).values),
        "pearson_p_vs_vote_frac": round(float(np.corrcoef(m["p"], m["vote_frac"])[0, 1]), 4),
        "temperature (fit to vote_frac)": round(temp, 3),
        "mean_confidence_w (at that temperature)": round(float(m["w"].mean()), 4),
        f"pairs_with_w>={min_conf}": int((m["w"] >= min_conf).sum()),
        f"accuracy_w>={min_conf}": acc((m["w"] >= min_conf).values),
    }
    if "mass_ab" in m:
        rep["median_answer_mass"] = round(float(pd.concat([m["mass_ab"], m["mass_ba"]]).median()), 4)
    gate = rep["accuracy_order_consistent (gate >= 0.60)"]
    rep["passes_gate"] = bool(gate is not None and gate >= 0.60)
    return rep


def cmd_report(args):
    rep = teacher_report(args.teacher, args.pairs, args.min_conf)
    for k, v in rep.items():
        print(f"{k:<46} {v}")
    out = args.json or os.path.splitext(args.teacher)[0] + "_report.json"
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"saved {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="VLM teacher: label pairs, or report on labels")
    sub = ap.add_subparsers(dest="cmd", required=True)

    lab = sub.add_parser("label", help="ask the VLM about each pair in both orders (GPU)")
    lab.add_argument("--pairs", default="data/processed/pairs.csv")
    lab.add_argument("--image-root", required=True, help="folder the pairs.csv image paths are relative to")
    lab.add_argument("--split", default="val", help="comma-separated: train, val (never tune on test)")
    lab.add_argument("--limit", type=int, help="random sample of N pairs (seeded)")
    lab.add_argument("--seed", type=int, default=0)
    lab.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="HF id or local path")
    lab.add_argument("--load-4bit", action="store_true", help="4-bit weights on one T4 (needs bitsandbytes)")
    lab.add_argument("--max-pixels", type=int, default=256 * 28 * 28,
                     help="per-image pixel budget for the VLM (default ~448x448, about 256 tokens)")
    lab.add_argument("--out", default="teacher/qwen7b.csv")
    lab.set_defaults(func=cmd_label)

    rep = sub.add_parser("report", help="teacher accuracy, flip rate, order-consistent accuracy (CPU)")
    rep.add_argument("--teacher", required=True)
    rep.add_argument("--pairs", default="data/processed/pairs.csv")
    rep.add_argument("--min-conf", type=float, default=0.2)
    rep.add_argument("--json", help="where to save the report (default: next to the teacher CSV)")
    rep.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
