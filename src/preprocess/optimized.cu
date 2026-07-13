// Post 1 — Tier 3: Optimized fused preprocessing
//
// Same single-pass fusion as fused.cu, with three targeted optimizations:
//
//  1. __ldg()  — routes source pixel reads through the read-only (texture)
//                cache path. On SM >= 3.5 this avoids L1 pollution from
//                irregular access and improves cache hit rate.
//
//  2. Branchless clamping — replace branchy min/max with fmaxf/fminf so
//                warp lanes never diverge on boundary pixels.
//
//  3. Constant folding on host — normalization constants are pre-folded into
//                pre_mul = inv_std / 255  and  pre_sub = mean / std
//                so the kernel body only does x * pre_mul - pre_sub (2 FMAs)
//                instead of x / 255, then subtract mean, then divide by std.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "cuda_check.cuh"
#include "timer.cuh"

// ---------------------------------------------------------------------------
// Optimized fused kernel
// ---------------------------------------------------------------------------
__global__ void k_preprocess_optimized(
    const uint8_t* __restrict__ src,
    int src_h, int src_w,
    float* __restrict__ dst,
    int dst_R,
    bool src_is_bgr,
    float scale_x, float scale_y,
    float3 pre_mul,   // (inv_std_r/255, inv_std_g/255, inv_std_b/255)
    float3 pre_sub)   // (mean_r/std_r,  mean_g/std_g,  mean_b/std_b)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_R || y >= dst_R) return;

    // Optimization 2: branchless coordinate computation using fmaxf/fminf
    float sx = fmaxf(0.f, fminf(src_w - 1.001f, (x + 0.5f) * scale_x - 0.5f));
    float sy = fmaxf(0.f, fminf(src_h - 1.001f, (y + 0.5f) * scale_y - 0.5f));

    int x0 = static_cast<int>(sx);
    int y0 = static_cast<int>(sy);
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);

    float wx = sx - x0;
    float wy = sy - y0;
    float w00 = (1.f - wx) * (1.f - wy);
    float w10 =        wx  * (1.f - wy);
    float w01 = (1.f - wx) *        wy;
    float w11 =        wx  *        wy;

    // Optimization 1: __ldg routes reads through read-only cache
    int off00 = (y0 * src_w + x0) * 3;
    int off10 = (y0 * src_w + x1) * 3;
    int off01 = (y1 * src_w + x0) * 3;
    int off11 = (y1 * src_w + x1) * 3;

    float c0 = __ldg(&src[off00])   * w00 + __ldg(&src[off10])   * w10
             + __ldg(&src[off01])   * w01 + __ldg(&src[off11])   * w11;
    float c1 = __ldg(&src[off00+1]) * w00 + __ldg(&src[off10+1]) * w10
             + __ldg(&src[off01+1]) * w01 + __ldg(&src[off11+1]) * w11;
    float c2 = __ldg(&src[off00+2]) * w00 + __ldg(&src[off10+2]) * w10
             + __ldg(&src[off01+2]) * w01 + __ldg(&src[off11+2]) * w11;

    float r = src_is_bgr ? c2 : c0;
    float g = c1;
    float b = src_is_bgr ? c0 : c2;

    // Optimization 3: folded normalization — 2 FMAs instead of 3 ops per channel
    int hw  = dst_R * dst_R;
    int idx = y * dst_R + x;
    dst[0 * hw + idx] = r * pre_mul.x - pre_sub.x;
    dst[1 * hw + idx] = g * pre_mul.y - pre_sub.y;
    dst[2 * hw + idx] = b * pre_mul.z - pre_sub.z;
}

// ---------------------------------------------------------------------------
// Host launcher — folds normalization constants once per launch
// ---------------------------------------------------------------------------
void preprocess_optimized(
    const uint8_t* d_src, int src_h, int src_w,
    float*         d_dst, int dst_R,
    bool bgr)
{
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};
    constexpr float kInv255 = 1.f / 255.f;

    float scale_x = static_cast<float>(src_w) / dst_R;
    float scale_y = static_cast<float>(src_h) / dst_R;

    // Fold: pre_mul = 1/(std*255),  pre_sub = mean/std
    float3 pre_mul = {kInv255 / std_[0], kInv255 / std_[1], kInv255 / std_[2]};
    float3 pre_sub = {mean[0] / std_[0], mean[1] / std_[1], mean[2] / std_[2]};

    const dim3 block(16, 16);
    const dim3 grid((dst_R + 15) / 16, (dst_R + 15) / 16);

    k_preprocess_optimized<<<grid, block>>>(
        d_src, src_h, src_w, d_dst, dst_R, bgr,
        scale_x, scale_y, pre_mul, pre_sub);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
int main()
{
    const int src_h = 720, src_w = 1280, dst_R = 560;
    const int src_pixels = src_h * src_w;
    const int dst_pixels = dst_R * dst_R;

    uint8_t* h_src = new uint8_t[src_pixels * 3];
    for (int i = 0; i < src_pixels * 3; ++i)
        h_src[i] = static_cast<uint8_t>(i % 256);

    uint8_t* d_src = nullptr;
    float*   d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, src_pixels * 3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, dst_pixels * 3 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, src_pixels * 3, cudaMemcpyHostToDevice));

    for (int i = 0; i < 10; ++i)
        preprocess_optimized(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        preprocess_optimized(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Optimized — 1 kernel + __ldg + folded consts]  avg latency: %.3f ms/img  (%.1f img/s)\n",
           avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    delete[] h_src;
    return 0;
}
