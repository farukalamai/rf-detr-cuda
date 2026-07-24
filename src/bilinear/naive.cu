// Post 2 — Tier 1: Manual bilinear grid sampling from global memory
//
// Given a feature map (C, H, W) and Q*P sampling locations in [-1, 1],
// compute bilinear-interpolated output (C, Q*P).
//
// One thread per sampling location. Each thread:
//   1. Unnormalizes from [-1, 1] to pixel coordinates (align_corners=False)
//   2. Floors to get the 4 neighboring texels
//   3. Reads each texel from global memory — irregular scatter across the map
//   4. Blends and writes, iterating over all C channels
//
// The problem: each thread reads from a different location, so consecutive
// threads hit different cache lines. No spatial reuse between threads.
// This is the baseline that shows the cost of irregular global memory access.

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "cuda_check.cuh"
#include "timer.cuh"

__global__ void k_grid_sample_naive(
    const float* __restrict__ feat,   // (C, H, W) — CHW layout
    int C, int H, int W,
    const float2* __restrict__ grid,  // (Q*P,) — coordinates in [-1, 1]
    int QP,
    float* __restrict__ out)          // (C, Q*P) — output
{
    int qp = blockIdx.x * blockDim.x + threadIdx.x;
    if (qp >= QP) return;

    float2 loc = grid[qp];

    // Unnormalize: align_corners=False matches PyTorch F.grid_sample default.
    // grid=-1 => pixel -0.5 (left edge), grid=+1 => pixel W-0.5 (right edge).
    float ix = (loc.x + 1.f) * 0.5f * W - 0.5f;
    float iy = (loc.y + 1.f) * 0.5f * H - 0.5f;

    int x0 = (int)floorf(ix), x1 = x0 + 1;
    int y0 = (int)floorf(iy), y1 = y0 + 1;

    float wx = ix - x0, wy = iy - y0;
    float w00 = (1.f - wx) * (1.f - wy);
    float w10 =        wx  * (1.f - wy);
    float w01 = (1.f - wx) *        wy;
    float w11 =        wx  *        wy;

    // Zero-padding: check bounds with & (branchless — no warp divergence)
    bool b00 = (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H);
    bool b10 = (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H);
    bool b01 = (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H);
    bool b11 = (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H);

    // Clamp for safe global memory access (OOB contribution zeroed via b** above)
    x0 = max(0, min(W - 1, x0)); x1 = max(0, min(W - 1, x1));
    y0 = max(0, min(H - 1, y0)); y1 = max(0, min(H - 1, y1));

    // One global memory read per channel per corner — irregular access
    for (int c = 0; c < C; ++c) {
        const float* f = feat + (long long)c * H * W;
        float val = (b00 ? w00 * f[y0 * W + x0] : 0.f)
                  + (b10 ? w10 * f[y0 * W + x1] : 0.f)
                  + (b01 ? w01 * f[y1 * W + x0] : 0.f)
                  + (b11 ? w11 * f[y1 * W + x1] : 0.f);
        out[(long long)c * QP + qp] = val;
    }
}

static void grid_sample_naive(
    const float* d_feat, int C, int H, int W,
    const float2* d_grid, int QP,
    float* d_out)
{
    const int BLOCK = 128;
    k_grid_sample_naive<<<(QP + BLOCK - 1) / BLOCK, BLOCK>>>(
        d_feat, C, H, W, d_grid, QP, d_out);
    CUDA_CHECK_LAST();
}

int main()
{
    // Shapes matching one feature level in RF-DETR MSDA context:
    //   C=256 channels, 80x80 feature map, 300 queries × 4 points each
    const int C = 256, H = 80, W = 80;
    const int Q = 300, P = 4, QP = Q * P;

    float*  h_feat = new float[(long long)C * H * W];
    float2* h_grid = new float2[QP];

    for (long long i = 0; i < (long long)C * H * W; ++i)
        h_feat[i] = (float)(i % 256) / 255.f;
    for (int i = 0; i < QP; ++i) {
        float t = (float)i / QP;
        h_grid[i] = make_float2(2.f * t - 1.f, 2.f * (t * 0.7f + 0.15f) - 1.f);
    }

    float*  d_feat; CUDA_CHECK(cudaMalloc(&d_feat, (long long)C * H * W * sizeof(float)));
    float2* d_grid; CUDA_CHECK(cudaMalloc(&d_grid, QP * sizeof(float2)));
    float*  d_out;  CUDA_CHECK(cudaMalloc(&d_out,  (long long)C * QP * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_feat, h_feat, (long long)C * H * W * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grid, h_grid, QP * sizeof(float2), cudaMemcpyHostToDevice));

    for (int i = 0; i < 50; ++i)
        grid_sample_naive(d_feat, C, H, W, d_grid, QP, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        grid_sample_naive(d_feat, C, H, W, d_grid, QP, d_out);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Naive — manual gather, %d threads]  avg latency: %.3f ms  (%.1f calls/s)\n",
           QP, avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaFree(d_feat));
    CUDA_CHECK(cudaFree(d_grid));
    CUDA_CHECK(cudaFree(d_out));
    delete[] h_feat;
    delete[] h_grid;
    return 0;
}
