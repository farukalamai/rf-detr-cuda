// Post 2 — Tier 3: Vectorized bilinear grid sampling with float4
//
// Same sampling problem, two structural changes from Tier 1:
//
//   1. Feature map layout: CHW -> HWC
//      At each spatial position (y, x), all C channels are contiguous.
//      float4 load at channel group c4 reads 4 consecutive channels in one
//      128-bit instruction instead of 4 separate 32-bit loads.
//
//   2. Thread assignment: one thread per (q*p) -> one thread per (c4, q*p)
//      Tier 1: QP threads, each loops over C channels (serial)
//      Tier 3: QP * C/4 threads, each handles one 4-channel group (parallel)
//      More threads = better GPU occupancy for small QP sizes.
//
// Layout: feat_hwc[(y*W + x)*C4 + c4] is a float4 holding channels c4*4..c4*4+3
//         at spatial position (y, x). 16-byte aligned because C=256 is divisible
//         by 4 and cudaMalloc guarantees 256-byte base alignment.

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "cuda_check.cuh"
#include "timer.cuh"

__global__ void k_grid_sample_vec4(
    const float4* __restrict__ feat,  // (H*W, C/4) in HWC-packed layout
    int C4, int H, int W,             // C4 = C / 4
    const float2* __restrict__ grid,  // (Q*P,) coords in [-1, 1]
    int QP,
    float4* __restrict__ out)         // (C/4, Q*P) — float4-packed channels
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= QP * C4) return;

    int c4 = tid / QP;
    int qp = tid % QP;

    float2 loc = grid[qp];
    float ix = (loc.x + 1.f) * 0.5f * W - 0.5f;
    float iy = (loc.y + 1.f) * 0.5f * H - 0.5f;

    int x0 = (int)floorf(ix), x1 = x0 + 1;
    int y0 = (int)floorf(iy), y1 = y0 + 1;

    float wx = ix - x0, wy = iy - y0;
    float w00 = (1.f - wx) * (1.f - wy);
    float w10 =        wx  * (1.f - wy);
    float w01 = (1.f - wx) *        wy;
    float w11 =        wx  *        wy;

    // Zero-padding via weight masking (branchless, no warp divergence)
    float fw00 = ((x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)) ? w00 : 0.f;
    float fw10 = ((x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H)) ? w10 : 0.f;
    float fw01 = ((x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H)) ? w01 : 0.f;
    float fw11 = ((x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)) ? w11 : 0.f;

    x0 = max(0, min(W - 1, x0)); x1 = max(0, min(W - 1, x1));
    y0 = max(0, min(H - 1, y0)); y1 = max(0, min(H - 1, y1));

    // 4 float4 loads: each fetches 4 channels at one spatial corner in 128 bits
    float4 v00 = feat[(y0 * W + x0) * C4 + c4];
    float4 v10 = feat[(y0 * W + x1) * C4 + c4];
    float4 v01 = feat[(y1 * W + x0) * C4 + c4];
    float4 v11 = feat[(y1 * W + x1) * C4 + c4];

    float4 val = {
        v00.x * fw00 + v10.x * fw10 + v01.x * fw01 + v11.x * fw11,
        v00.y * fw00 + v10.y * fw10 + v01.y * fw01 + v11.y * fw11,
        v00.z * fw00 + v10.z * fw10 + v01.z * fw01 + v11.z * fw11,
        v00.w * fw00 + v10.w * fw10 + v01.w * fw01 + v11.w * fw11
    };

    out[(long long)c4 * QP + qp] = val;
}

static void grid_sample_vec4(
    const float4* d_feat, int C, int H, int W,
    const float2* d_grid, int QP,
    float4* d_out)
{
    const int C4 = C / 4;
    const int BLOCK = 128;
    k_grid_sample_vec4<<<(QP * C4 + BLOCK - 1) / BLOCK, BLOCK>>>(
        d_feat, C4, H, W, d_grid, QP, d_out);
    CUDA_CHECK_LAST();
}

int main()
{
    const int C = 256, H = 80, W = 80;
    const int Q = 300, P = 4, QP = Q * P;
    const int C4 = C / 4;

    // Feature map in HWC layout stored as float4:
    // h_feat[(y*W + x)*C4 + c4] = channels c4*4..c4*4+3 at spatial pos (y,x)
    float4* h_feat = new float4[(long long)H * W * C4];
    float2* h_grid = new float2[QP];

    for (long long i = 0; i < (long long)H * W * C4; ++i)
        h_feat[i] = make_float4(
            (float)((i * 4 + 0) % 256) / 255.f,
            (float)((i * 4 + 1) % 256) / 255.f,
            (float)((i * 4 + 2) % 256) / 255.f,
            (float)((i * 4 + 3) % 256) / 255.f);
    for (int i = 0; i < QP; ++i) {
        float t = (float)i / QP;
        h_grid[i] = make_float2(2.f * t - 1.f, 2.f * (t * 0.7f + 0.15f) - 1.f);
    }

    float4* d_feat; CUDA_CHECK(cudaMalloc(&d_feat, (long long)H * W * C4 * sizeof(float4)));
    float2* d_grid; CUDA_CHECK(cudaMalloc(&d_grid, QP * sizeof(float2)));
    float4* d_out;  CUDA_CHECK(cudaMalloc(&d_out,  (long long)C4 * QP * sizeof(float4)));

    CUDA_CHECK(cudaMemcpy(d_feat, h_feat, (long long)H * W * C4 * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grid, h_grid, QP * sizeof(float2), cudaMemcpyHostToDevice));

    for (int i = 0; i < 50; ++i)
        grid_sample_vec4(d_feat, C, H, W, d_grid, QP, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        grid_sample_vec4(d_feat, C, H, W, d_grid, QP, d_out);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Vectorized — float4 HWC, %d threads]  avg latency: %.3f ms  (%.1f calls/s)\n",
           QP * C4, avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaFree(d_feat));
    CUDA_CHECK(cudaFree(d_grid));
    CUDA_CHECK(cudaFree(d_out));
    delete[] h_feat;
    delete[] h_grid;
    return 0;
}
