"""Kaggle script kernel: clone keepr at a pinned ref, find the inputs, run one shell job per GPU.

This file is a template. `scripts/kaggle_run/push.py` fills in REF and JOBS, writes it with a
kernel-metadata.json into a temp folder, and pushes it with `python -m kaggle kernels push`.
It is the script version of notebooks/kaggle_launcher.ipynb (same clone, same $DATA), so runs
can be started from the command line without opening the Kaggle UI.

Each job runs with CUDA_VISIBLE_DEVICES set to its own GPU (job i -> GPU i % n_gpus), in parallel,
and its output goes to /kaggle/working/logs/<name>.log as well as to the kernel log.
Env vars every job sees: DATA (Phototriage folder), TEACHER (qwen7b_train.csv or empty),
FEATS (keepr-feats folder or empty), REPO.
"""
import glob, os, subprocess, sys, time, datetime, threading

REF = "__REF__"
JOBS = __JOBS__  # list of (name, shell command)
SETUP = __SETUP__  # shell command run once after pip install, before the jobs ("" for none)

t0 = time.time()
print("SCRIPT_START_UTC", datetime.datetime.utcnow().isoformat(), flush=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv || echo no GPU",
                     shell=True, capture_output=True, text=True).stdout, flush=True)

REPO = "/tmp/keepr"  # not under /kaggle/working, so the repo is not saved as output
subprocess.run(["git", "clone", "-q", "https://github.com/hamxa296/keepr.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", REF], check=True)
COMMIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("KEEPR_COMMIT", COMMIT, flush=True)
os.chdir(REPO)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)

for d in sorted(os.listdir("/kaggle/input")):
    print("INPUT /kaggle/input/" + d, flush=True)
pl = glob.glob("/kaggle/input/**/train_pairlist.txt", recursive=True)
im = glob.glob("/kaggle/input/**/000001-01.JPG", recursive=True)
env = dict(os.environ, REPO=REPO)
env["DATA"] = os.path.commonpath([os.path.dirname(pl[0]), os.path.dirname(im[0])]) if pl and im else ""
t = glob.glob("/kaggle/input/**/qwen7b_train.csv", recursive=True)
env["TEACHER"] = t[0] if t else ""
f = glob.glob("/kaggle/input/**/keepr-feats*", recursive=True) or glob.glob("/kaggle/input/**/*feats*", recursive=True)
env["FEATS"] = f[0] if f else ""
print("DATA =", env["DATA"], "| TEACHER =", env["TEACHER"], "| FEATS =", env["FEATS"], flush=True)

os.makedirs("/kaggle/working/logs", exist_ok=True)
if SETUP:
    print("SETUP:", SETUP, flush=True)
    r = subprocess.run(["bash", "-c", SETUP], env=env)
    print("SETUP_EXIT", r.returncode, flush=True)

import torch
n_gpu = max(torch.cuda.device_count(), 1)
results = {}


def run(i, name, cmd):
    e = dict(env, CUDA_VISIBLE_DEVICES=str(i % n_gpu))
    log = open(f"/kaggle/working/logs/{name}.log", "w")
    print(f"JOB_START {name} gpu={i % n_gpu}: {cmd}", flush=True)
    p = subprocess.Popen(["bash", "-c", cmd], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line); log.flush()
        print(f"[{name}] {line}", end="", flush=True)
    results[name] = p.wait()
    print(f"JOB_END {name} exit={results[name]} t={time.time() - t0:.0f}s", flush=True)


threads = [threading.Thread(target=run, args=(i, n, c)) for i, (n, c) in enumerate(JOBS)]
for th in threads:
    th.start()
for th in threads:
    th.join()

with open("/kaggle/working/KEEPR_COMMIT.txt", "w") as fh:
    print(COMMIT, *[f"{n}: {c}" for n, c in JOBS], sep="\n", file=fh)
print("RESULTS", results, "SCRIPT_SECONDS", round(time.time() - t0, 1), flush=True)
