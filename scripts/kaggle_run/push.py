"""Push a keepr run to Kaggle from the command line.

    python scripts/kaggle_run/push.py --slug keepr-kd-s12 --ref <commit> \
        --dataset hamxa296/phototriage-keepr --dataset hamxa296/keepr-qwen7b \
        --job "kd_s1=python -m keepr.train ..." --job "kd_s2=..."

Writes runner.py (REF and JOBS filled in) and kernel-metadata.json into a temp folder, then runs
`python -m kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4`. The kernel is private.
Poll with `python -m kaggle kernels status hamxa296/<slug>`, fetch with
`python -m kaggle kernels output hamxa296/<slug> -p <dir>`.
"""
import argparse, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--slug", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--dataset", action="append", default=[])
ap.add_argument("--kernel-source", action="append", default=[], help="another kernel's output as input, e.g. hamxa296/keepr-probe")
ap.add_argument("--job", action="append", default=[], help="name=shell command")
ap.add_argument("--setup", default="")
ap.add_argument("--user", default="hamxa296")
ap.add_argument("--no-gpu", action="store_true")
a = ap.parse_args()

jobs = [tuple(j.split("=", 1)) for j in a.job]
src = open(os.path.join(HERE, "runner.py"), encoding="utf-8").read()
src = src.replace("__REF__", a.ref).replace("__JOBS__", repr(jobs)).replace("__SETUP__", repr(a.setup))
d = tempfile.mkdtemp(prefix=f"kaggle_{a.slug}_")
open(os.path.join(d, "run.py"), "w", encoding="utf-8").write(src)
meta = {"id": f"{a.user}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.no_gpu, "enable_internet": True,
        "dataset_sources": a.dataset, "competition_sources": [], "kernel_sources": a.kernel_source}
json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
cmd = [sys.executable, "-m", "kaggle", "kernels", "push", "-p", d]
if not a.no_gpu:
    cmd += ["--accelerator", "NvidiaTeslaT4"]
print(" ".join(cmd))
sys.exit(subprocess.run(cmd).returncode)
