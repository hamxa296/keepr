"""Kaggle GPU smoke test: confirms the GPU type, CUDA, fp16 speed and dataset mount.

Push with:  kaggle kernels push -p scripts/kaggle_smoke --accelerator NvidiaTeslaT4
The first line printed is the UTC time the script started, so (start - push time) = queue wait.
"""
import datetime, json, os, subprocess, time

t0 = time.time()
print("SCRIPT_START_UTC", datetime.datetime.utcnow().isoformat())
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv"], capture_output=True, text=True).stdout)

import torch
info = {"torch": torch.__version__, "cuda": torch.version.cuda,
        "available": torch.cuda.is_available(), "count": torch.cuda.device_count(),
        "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
print("TORCH", json.dumps(info))

for i in range(torch.cuda.device_count()):
    dev = f"cuda:{i}"
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize(dev)
    s = time.time(); n = 50
    for _ in range(n):
        a @ b
    torch.cuda.synchronize(dev)
    tflops = 2 * 4096**3 * n / (time.time() - s) / 1e12
    print(f"FP16_MATMUL {dev} {tflops:.1f} TFLOPS")

for root in ["/kaggle/input"]:
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        n = sum(len(f) for _, _, f in os.walk(p))
        print("INPUT", p, n, "files")

print("SCRIPT_SECONDS", round(time.time() - t0, 1))
