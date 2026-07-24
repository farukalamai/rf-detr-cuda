// Post 2 — Tier 2: Bilinear grid sampling with CUDA texture objects
//
// Same sampling problem as Tier 1, but we delegate the bilinear interpolation
// to the hardware texture unit via tex2DLayered.
//
// The feature map is stored as a layered 2D CUDA array — one layer per channel.
// cudaFilterModeLinear tells the texture unit to do bilinear blending in the
// texture cache (L1), which is optimized for 2D spatial locality.
//
// Two wins over naive:
//   1. Hardware interpolation: one tex2DLayered call replaces 4 float loads + blend
//   2. Texture L1 cache: 2D spatial reuse — nearby samples hit the same cache lines
//
// Coordinate convention: unnormalized, with texel center at (0.5, 0.5).
// To match align_corners=False: tex_coord = (grid + 1) * dim / 2
// (This is pixel_coord + 0.5 where pixel_coord = (grid+1)*dim/2 - 0.5)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#include "cuda_check.cuh"
#include "timer.cuh"

__global__ void k_grid_sample_tex(
    cudaTextureObject_t tex,          // layered 2D: W x H x C layers
    int C, int H, int W,
    const float2* __restrict__ grid,  // (Q*P,) coords in [-1, 1]
    int QP,
    float* __restrict__ out)          // (C, Q*P)
{
    int qp = blockIdx.x * blockDim.x + threadIdx.x;
    if (qp >= QP) return;

    float2 loc = grid[qp];

    // Convert to texture coordinates (unnormalized, align_corners=False).
    // tex coord = pixel_center + 0.5 = ((grid+1)*dim/2 - 0.5) + 0.5 = (grid+1)*dim/2
    float tx = (loc.x + 1.f) * 0.5f * W;
    float ty = (loc.y + 1.f) * 0.5f * H;

    // One hardware bilinear interpolation per channel — no explicit floor/gather/blend
    for (int c = 0; c < C; ++c)
        out[(long long)c * QP + qp] = tex2DLayered<float>(tex, tx, ty, c);
}

static void grid_sample_tex(
    cudaTextureObject_t tex,
    int C, int H, int W,
    const float2* d_grid, int QP,
    float* d_out)
{
    const int BLOCK = 128;
    k_grid_sample_tex<<<(QP + BLOCK - 1) / BLOCK, BLOCK>>>(
        tex, C, H, W, d_grid, QP, d_out);
    CUDA_CHECK_LAST();
}

int main()
{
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

    // ---------------------------------------------------------------------------
    // Build layered 2D CUDA array (one layer per channel, CHW → layer×H×W)
    // ---------------------------------------------------------------------------
    cudaChannelFormatDesc chan = cudaCreateChannelDesc<float>();
    cudaExtent extent = make_cudaExtent(W, H, C);
    cudaArray_t cu_arr;
    CUDA_CHECK(cudaMalloc3DArray(&cu_arr, &chan, extent, cudaArrayLayered));

    // CHW host layout (C, H, W) maps directly to (layer, y, x) in the layered array
    cudaMemcpy3DParms cp = {};
    cp.srcPtr   = make_cudaPitchedPtr(h_feat, W * sizeof(float), W, H);
    cp.dstArray = cu_arr;
    cp.extent   = extent;
    cp.kind     = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&cp));

    // ---------------------------------------------------------------------------
    // Create texture object
    // ---------------------------------------------------------------------------
    cudaResourceDesc resDesc = {};
    resDesc.resType          = cudaResourceTypeArray;
    resDesc.res.array.array  = cu_arr;

    cudaTextureDesc texDesc  = {};
    texDesc.addressMode[0]   = cudaAddressModeBorder;   // OOB -> 0 (border mode: matches F.grid_sample zeros padding)
    texDesc.addressMode[1]   = cudaAddressModeBorder;
    texDesc.filterMode       = cudaFilterModeLinear;  // hardware bilinear interpolation
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;                     // pixel coords in [0, W] x [0, H]

    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr));

    float2* d_grid; CUDA_CHECK(cudaMalloc(&d_grid, QP * sizeof(float2)));
    float*  d_out;  CUDA_CHECK(cudaMalloc(&d_out,  (long long)C * QP * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_grid, h_grid, QP * sizeof(float2), cudaMemcpyHostToDevice));

    for (int i = 0; i < 50; ++i)
        grid_sample_tex(tex, C, H, W, d_grid, QP, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        grid_sample_tex(tex, C, H, W, d_grid, QP, d_out);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Texture — tex2DLayered + HW bilinear, %d threads]  avg latency: %.3f ms  (%.1f calls/s)\n",
           QP, avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaDestroyTextureObject(tex));
    CUDA_CHECK(cudaFreeArray(cu_arr));
    CUDA_CHECK(cudaFree(d_grid));
    CUDA_CHECK(cudaFree(d_out));
    delete[] h_feat;
    delete[] h_grid;
    return 0;
}
