"""
Post 1 benchmark — RF-DETR preprocessing pipeline.

Compares latency across CPU baselines and custom CUDA tiers.

Usage:
    python scripts/bench_preprocess.py

Requirements:
    uv pip install torch torchvision opencv-python-headless numpy pillow
    Build CUDA binaries first:
        cmake -B build -DCMAKE_CUDA_ARCHITECTURES=<arch>
        cmake --build build
"""

import os
import time
import subprocess

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image as PILImage

REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(REPO_ROOT, "assets", "test_img.jpg")
DST_R      = 560
N_WARMUP   = 50
N_ITERS    = 500
MEAN       = [0.485, 0.456, 0.406]
STD        = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Custom CUDA tiers — run FIRST before PyTorch claims the GPU context
# ---------------------------------------------------------------------------
def run_cuda_binary(binary_path):
    """Run a standalone CUDA binary and parse its reported latency."""
    if not os.path.exists(binary_path):
        return None, "binary not found"
    try:
        r = subprocess.run([binary_path], capture_output=True, timeout=120)
        stdout = r.stdout.decode("utf-8", errors="replace")
        if r.returncode != 0:
            stderr = r.stderr.decode("utf-8", errors="replace")
            return None, f"exit {r.returncode}: {stderr[:120].strip()}"
        for line in stdout.splitlines():
            if "avg latency" in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "latency:":
                        return float(parts[i + 1]), None
        return None, f"no 'avg latency' in output: {repr(stdout[:80])}"
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# CPU baseline 1: torchvision
# ---------------------------------------------------------------------------
def bench_torchvision_cpu(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = PILImage.fromarray(img_rgb)

    def run():
        t = TF.resize(img_pil, [DST_R, DST_R])
        t = TF.to_tensor(t)
        t = TF.normalize(t, MEAN, STD)
        return t

    for _ in range(N_WARMUP):
        run()
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        run()
    return (time.perf_counter() - t0) / N_ITERS * 1000


# ---------------------------------------------------------------------------
# CPU baseline 2: OpenCV + NumPy
# ---------------------------------------------------------------------------
def bench_opencv_cpu(img_bgr):
    mean_np = np.array(MEAN, dtype=np.float32).reshape(1, 1, 3)
    std_np  = np.array(STD,  dtype=np.float32).reshape(1, 1, 3)

    def run():
        r = cv2.resize(img_bgr, (DST_R, DST_R), interpolation=cv2.INTER_LINEAR)
        r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
        r = (r.astype(np.float32) / 255.0 - mean_np) / std_np
        return r.transpose(2, 0, 1)

    for _ in range(N_WARMUP):
        run()
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        run()
    return (time.perf_counter() - t0) / N_ITERS * 1000


# ---------------------------------------------------------------------------
# GPU baseline: torchvision on CUDA
# ---------------------------------------------------------------------------
def bench_torchvision_gpu(img_bgr):
    if not torch.cuda.is_available():
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_t   = torch.from_numpy(img_rgb).cuda()
    mean_t  = torch.tensor(MEAN, device="cuda").view(3, 1, 1)
    std_t   = torch.tensor(STD,  device="cuda").view(3, 1, 1)

    def run():
        t = img_t.permute(2, 0, 1).float() / 255.0
        t = TF.resize(t, [DST_R, DST_R], antialias=True)
        return (t - mean_t) / std_t

    for _ in range(N_WARMUP):
        run()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(N_ITERS):
        run()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / N_ITERS


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    h, w = img_bgr.shape[:2]
    print(f"\nRF-DETR Preprocessing Benchmark")
    print(f"Image  : {os.path.basename(IMAGE_PATH)} ({w}x{h}) -> {DST_R}x{DST_R}")
    if torch.cuda.is_available():
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"Iters  : {N_ITERS} (+ {N_WARMUP} warmup)\n")

    results = {}

    # --- Run CUDA binaries FIRST, before PyTorch initializes the GPU context ---
    print("Running custom CUDA kernels...")
    cuda_tiers = [
        ("Naive CUDA  (4 kernels)",     "bench_preprocess_naive"),
        ("Fused CUDA  (1 kernel)",       "bench_preprocess_fused"),
        ("Optimized CUDA (__ldg+fold)",  "bench_preprocess_optimized"),
    ]
    for name, exe in cuda_tiers:
        binary = os.path.join(REPO_ROOT, "build", exe)
        ms, err = run_cuda_binary(binary)
        if ms is not None:
            results[name] = ms
            print(f"  {name}: {ms:.3f} ms")
        else:
            print(f"  [skipped] {name}: {err}")

    # --- CPU baselines ---
    print("\nRunning CPU baselines...")
    results["torchvision CPU"]    = bench_torchvision_cpu(img_bgr)
    results["OpenCV + NumPy CPU"] = bench_opencv_cpu(img_bgr)

    # --- GPU baseline (PyTorch initializes CUDA here) ---
    print("Running GPU baseline (torchvision CUDA)...")
    ms = bench_torchvision_gpu(img_bgr)
    if ms is not None:
        results["torchvision GPU"] = ms

    # --- Print table ordered by latency ---
    ordered = [
        "torchvision CPU",
        "OpenCV + NumPy CPU",
        "torchvision GPU",
        "Naive CUDA  (4 kernels)",
        "Fused CUDA  (1 kernel)",
        "Optimized CUDA (__ldg+fold)",
    ]

    baseline_ms = results.get("torchvision CPU", 1.0)
    print("\n" + "=" * 70)
    print(f"{'Implementation':<40} {'ms/img':>8} {'img/s':>8} {'Speedup':>8}")
    print("=" * 70)
    for name in ordered:
        if name not in results:
            continue
        ms = results[name]
        fps     = 1000.0 / ms
        speedup = "baseline" if name == "torchvision CPU" else f"{baseline_ms/ms:.2f}x"
        print(f"{name:<40} {ms:>8.3f} {fps:>8.1f} {speedup:>8}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
