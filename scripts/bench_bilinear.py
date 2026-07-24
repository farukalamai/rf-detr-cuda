"""
Benchmark: bilinear grid sampling
Compares PyTorch F.grid_sample (CPU + GPU) vs our CUDA kernels.

Run CUDA standalone binaries FIRST — before torch initializes the GPU context —
to avoid memory pressure from PyTorch's CUDA allocator.

Usage:
    uv run scripts/bench_bilinear.py
"""

import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(REPO_ROOT, "build")

# Benchmark parameters (must match the CUDA drivers)
C, H, W = 256, 80, 80
Q, P = 300, 4
N_WARMUP = 50
N_ITERS  = 5000


def run_binary(name):
    binary = os.path.join(BUILD_DIR, name)
    if not os.path.isfile(binary):
        print(f"  [SKIP] {binary} not found — run cmake --build build first")
        return None
    result = subprocess.run([binary], capture_output=True)
    stdout = result.stdout.decode("utf-8", errors="replace")
    for line in stdout.splitlines():
        if "avg latency:" in line:
            try:
                return float(line.split("avg latency:")[1].strip().split()[0])
            except (IndexError, ValueError):
                pass
    print(f"  [WARN] could not parse latency from: {stdout.strip()}")
    return None


def benchmark_torch_cpu(feat, grid):
    import torch
    import torch.nn.functional as F

    feat_cpu = feat.cpu()
    grid_cpu = grid.cpu()

    for _ in range(10):
        F.grid_sample(feat_cpu, grid_cpu, mode="bilinear",
                      padding_mode="zeros", align_corners=False)

    t0 = time.perf_counter()
    for _ in range(200):
        F.grid_sample(feat_cpu, grid_cpu, mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000 / 200


def benchmark_torch_gpu(feat, grid):
    import torch
    import torch.nn.functional as F

    for _ in range(N_WARMUP):
        F.grid_sample(feat, grid, mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        F.grid_sample(feat, grid, mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000 / N_ITERS


def main():
    print("=" * 70)
    print("Bilinear Grid Sampling Benchmark")
    print(f"  Feature map: ({C}, {H}, {W})   Grid: ({Q}*{P}={Q*P} locations)")
    print(f"  {N_ITERS} iterations, {N_WARMUP} warmup")
    print("=" * 70)

    # --- run CUDA binaries first (before PyTorch touches the GPU) ---
    print("\nRunning CUDA kernels...")
    naive_ms = run_binary("bench_bilinear_naive")
    tex_ms   = run_binary("bench_bilinear_texture")
    vec_ms   = run_binary("bench_bilinear_vec")

    # --- PyTorch baselines ---
    print("\nRunning PyTorch baselines...")
    try:
        import torch
        import torch.nn.functional as F
        if not torch.cuda.is_available():
            print("  [SKIP] CUDA not available")
            return

        feat = torch.rand(1, C, H, W, device="cuda")
        # F.grid_sample grid: (N, H_out, W_out, 2), values in [-1, 1]
        grid = torch.rand(1, 1, Q * P, 2, device="cuda") * 2 - 1

        cpu_ms = benchmark_torch_cpu(feat, grid)
        gpu_ms = benchmark_torch_gpu(feat, grid)
    except ImportError:
        print("  [SKIP] torch not installed")
        cpu_ms = gpu_ms = None

    # --- table ---
    print()
    print(f"{'Implementation':<40} {'Latency (ms)':>13} {'vs F.grid_sample GPU':>21}")
    print("-" * 76)

    baseline = gpu_ms

    def row(label, ms):
        if ms is None:
            print(f"  {label:<38} {'N/A':>13}")
            return
        speedup = f"{baseline/ms:.1f}x" if baseline else "—"
        print(f"  {label:<38} {ms:>13.3f} {speedup:>21}")

    row("F.grid_sample (CPU)", cpu_ms)
    row("F.grid_sample (CUDA)", gpu_ms)
    row("Naive CUDA (manual gather)", naive_ms)
    row("Texture CUDA (tex2DLayered)", tex_ms)
    row("Vectorized CUDA (float4 HWC)", vec_ms)

    print()


if __name__ == "__main__":
    main()
