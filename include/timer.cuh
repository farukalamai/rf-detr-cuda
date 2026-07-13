#pragma once

#include "cuda_check.cuh"

struct GpuTimer {
    cudaEvent_t start_, stop_;

    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    void stop()  { CUDA_CHECK(cudaEventRecord(stop_));  }

    // Returns elapsed time in milliseconds. Blocks until stop event completes.
    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};
