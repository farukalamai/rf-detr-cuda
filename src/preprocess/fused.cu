// Post 1 — Tier 2: Fused preprocessing (single kernel)
//
// All 4 steps — bilinear resize, BGR->RGB swap, normalize, HWC->CHW —
// collapsed into one kernel. One kernel launch, one read from source,
// one write to destination. No intermediate allocations.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "cuda_check.cuh"
#include "timer.cuh"

// ---------------------------------------------------------------------------
// Fused kernel: one thread per output pixel (x, y)
// Reads source once, writes directly into CHW float layout.
// ---------------------------------------------------------------------------
__global__ void k_preprocess_fused(
    const uint8_t* __restrict__ src,
    int src_h, int src_w,
    float* __restrict__ dst,
    int dst_R,
    bool src_is_bgr,
    float scale_x, float scale_y,
    float mean_r, float mean_g, float mean_b,
    float std_r,  float std_g,  float std_b)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_R || y >= dst_R) return;

    // --- Step 1: map output pixel to source coordinates ---
    float sx = (x + 0.5f) * scale_x - 0.5f;
    float sy = (y + 0.5f) * scale_y - 0.5f;

    int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(sx))));
    int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(sy))));
    int x1 = min(src_w - 1, x0 + 1);
    int y1 = min(src_h - 1, y0 + 1);

    float wx = sx - x0;
    float wy = sy - y0;
    float w00 = (1.f - wx) * (1.f - wy);
    float w10 =        wx  * (1.f - wy);
    float w01 = (1.f - wx) *        wy;
    float w11 =        wx  *        wy;

    // --- Step 2: bilinear sample all 3 channels ---
    const uint8_t* p00 = src + (y0 * src_w + x0) * 3;
    const uint8_t* p10 = src + (y0 * src_w + x1) * 3;
    const uint8_t* p01 = src + (y1 * src_w + x0) * 3;
    const uint8_t* p11 = src + (y1 * src_w + x1) * 3;

    float c0 = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    float c1 = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    float c2 = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;

    // --- Step 3: BGR -> RGB ---
    float r = src_is_bgr ? c2 : c0;
    float g = c1;
    float b = src_is_bgr ? c0 : c2;

    // --- Step 4: normalize + write CHW ---
    int hw  = dst_R * dst_R;
    int idx = y * dst_R + x;
    dst[0 * hw + idx] = (r / 255.f - mean_r) / std_r;
    dst[1 * hw + idx] = (g / 255.f - mean_g) / std_g;
    dst[2 * hw + idx] = (b / 255.f - mean_b) / std_b;
}

// ---------------------------------------------------------------------------
// Host launcher
// ---------------------------------------------------------------------------
void preprocess_fused(
    const uint8_t* d_src, int src_h, int src_w,
    float*         d_dst, int dst_R,
    bool bgr)
{
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};

    float scale_x = static_cast<float>(src_w) / dst_R;
    float scale_y = static_cast<float>(src_h) / dst_R;

    const dim3 block(16, 16);
    const dim3 grid((dst_R + 15) / 16, (dst_R + 15) / 16);

    k_preprocess_fused<<<grid, block>>>(
        d_src, src_h, src_w, d_dst, dst_R, bgr,
        scale_x, scale_y,
        mean[0], mean[1], mean[2],
        std_[0], std_[1], std_[2]);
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
        preprocess_fused(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        preprocess_fused(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Fused — 1 kernel]   avg latency: %.3f ms/img  (%.1f img/s)\n",
           avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    delete[] h_src;
    return 0;
}
