// Post 1 — Tier 1: Naive preprocessing (4 separate kernels)
//
// The simplest possible approach: each step is a separate kernel launch.
// Four passes over the image, four round-trips to global memory.
// This is the baseline we optimize against in fused.cu and optimized.cu.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "cuda_check.cuh"
#include "timer.cuh"

// ---------------------------------------------------------------------------
// Kernel 1: Bilinear resize (H, W, 3) -> (dst_R, dst_R, 3), HWC layout
// ---------------------------------------------------------------------------
__global__ void k_resize(
    const uint8_t* __restrict__ src, int src_h, int src_w,
    uint8_t*       __restrict__ dst, int dst_R)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // output col
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // output row
    if (x >= dst_R || y >= dst_R) return;

    float scale_x = static_cast<float>(src_w) / dst_R;
    float scale_y = static_cast<float>(src_h) / dst_R;

    // Map output pixel center to source coordinates
    float sx = (x + 0.5f) * scale_x - 0.5f;
    float sy = (y + 0.5f) * scale_y - 0.5f;

    int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(sx))));
    int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(sy))));
    int x1 = min(src_w - 1, x0 + 1);
    int y1 = min(src_h - 1, y0 + 1);

    float wx = sx - x0;
    float wy = sy - y0;

    for (int c = 0; c < 3; ++c) {
        float v00 = src[(y0 * src_w + x0) * 3 + c];
        float v10 = src[(y0 * src_w + x1) * 3 + c];
        float v01 = src[(y1 * src_w + x0) * 3 + c];
        float v11 = src[(y1 * src_w + x1) * 3 + c];

        float val = (1.f - wy) * ((1.f - wx) * v00 + wx * v10)
                  +        wy  * ((1.f - wx) * v01 + wx * v11);

        dst[(y * dst_R + x) * 3 + c] = static_cast<uint8_t>(val + 0.5f);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: BGR -> RGB channel swap, in-place, HWC layout
// ---------------------------------------------------------------------------
__global__ void k_bgr2rgb(uint8_t* img, int n_pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pixels) return;

    uint8_t tmp   = img[i * 3 + 0];   // B
    img[i * 3 + 0] = img[i * 3 + 2]; // B <- R
    img[i * 3 + 2] = tmp;             // R <- B
}

// ---------------------------------------------------------------------------
// Kernel 3: Normalize pixels: out = (x/255 - mean) / std, HWC layout
//           Writes float output still in HWC layout.
// ---------------------------------------------------------------------------
__global__ void k_normalize(
    const uint8_t* __restrict__ src,
    float*         __restrict__ dst,
    int n_pixels,
    float mean_r, float mean_g, float mean_b,
    float std_r,  float std_g,  float std_b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pixels) return;

    dst[i * 3 + 0] = (src[i * 3 + 0] / 255.f - mean_r) / std_r;
    dst[i * 3 + 1] = (src[i * 3 + 1] / 255.f - mean_g) / std_g;
    dst[i * 3 + 2] = (src[i * 3 + 2] / 255.f - mean_b) / std_b;
}

// ---------------------------------------------------------------------------
// Kernel 4: HWC -> CHW transpose
//           Input:  float (H, W, 3)
//           Output: float (3, H, W)
// ---------------------------------------------------------------------------
__global__ void k_hwc2chw(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int H, int W)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int hw = H * W;
    for (int c = 0; c < 3; ++c) {
        dst[c * hw + y * W + x] = src[(y * W + x) * 3 + c];
    }
}

// ---------------------------------------------------------------------------
// Host-side pipeline: allocates intermediates, launches 4 kernels
// ---------------------------------------------------------------------------
void preprocess_naive(
    const uint8_t* d_src, int src_h, int src_w,
    float*         d_dst, int dst_R,
    bool bgr)
{
    int n_pixels = dst_R * dst_R;

    // Intermediate buffers
    uint8_t* d_resized   = nullptr;
    float*   d_float_hwc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_resized,   n_pixels * 3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_float_hwc, n_pixels * 3 * sizeof(float)));

    const dim3 block2d(16, 16);
    const dim3 grid2d((dst_R + 15) / 16, (dst_R + 15) / 16);
    const int  block1d = 256;
    const int  grid1d  = (n_pixels + block1d - 1) / block1d;

    // ImageNet mean / std (RGB order)
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};

    // Kernel 1: resize
    k_resize<<<grid2d, block2d>>>(d_src, src_h, src_w, d_resized, dst_R);
    CUDA_CHECK_LAST();

    // Kernel 2: BGR->RGB (only if source is BGR)
    if (bgr) {
        k_bgr2rgb<<<grid1d, block1d>>>(d_resized, n_pixels);
        CUDA_CHECK_LAST();
    }

    // Kernel 3: normalize -> float HWC
    k_normalize<<<grid1d, block1d>>>(
        d_resized, d_float_hwc, n_pixels,
        mean[0], mean[1], mean[2],
        std_[0], std_[1], std_[2]);
    CUDA_CHECK_LAST();

    // Kernel 4: HWC -> CHW
    k_hwc2chw<<<grid2d, block2d>>>(d_float_hwc, d_dst, dst_R, dst_R);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cudaFree(d_resized));
    CUDA_CHECK(cudaFree(d_float_hwc));
}

// ---------------------------------------------------------------------------
// Simple correctness + timing driver
// ---------------------------------------------------------------------------
int main()
{
    // Synthetic 720p BGR image
    const int src_h = 720, src_w = 1280, dst_R = 560;
    const int src_pixels = src_h * src_w;
    const int dst_pixels = dst_R * dst_R;

    // Host image: ramp pattern
    uint8_t* h_src = new uint8_t[src_pixels * 3];
    for (int i = 0; i < src_pixels * 3; ++i)
        h_src[i] = static_cast<uint8_t>(i % 256);

    // Device buffers
    uint8_t* d_src = nullptr;
    float*   d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, src_pixels * 3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, dst_pixels * 3 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, src_pixels * 3, cudaMemcpyHostToDevice));

    // Warm-up
    for (int i = 0; i < 10; ++i)
        preprocess_naive(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark: 500 iterations
    GpuTimer timer;
    const int N = 5000;
    timer.start();
    for (int i = 0; i < N; ++i)
        preprocess_naive(d_src, src_h, src_w, d_dst, dst_R, /*bgr=*/true);
    timer.stop();

    float avg_ms = timer.elapsed_ms() / N;
    printf("[Naive — 4 kernels]  avg latency: %.3f ms/img  (%.1f img/s)\n",
           avg_ms, 1000.f / avg_ms);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    delete[] h_src;
    return 0;
}
