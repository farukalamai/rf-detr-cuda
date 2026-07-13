#pragma once

#include <cstdint>

// Bilinear blend of 4 corner values.
// wx, wy are the fractional parts: w = frac(coord).
__device__ __forceinline__ float bilinear_blend(
    float v00, float v10, float v01, float v11,
    float wx,  float wy)
{
    return (1.f - wy) * ((1.f - wx) * v00 + wx * v10)
         +        wy  * ((1.f - wx) * v01 + wx * v11);
}

// Clamp integer index to [0, max_val].
__device__ __forceinline__ int clamp_idx(int idx, int max_val) {
    return max(0, min(idx, max_val));
}

// Convert a flat CHW index to (c, h, w).
__device__ __forceinline__ void chw_idx(int flat, int H, int W,
                                         int& c, int& h, int& w) {
    w = flat % W;
    h = (flat / W) % H;
    c = flat / (H * W);
}
