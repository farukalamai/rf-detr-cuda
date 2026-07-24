cmake_minimum_required(VERSION 3.20)
project(rf-detr-cuda CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Set your GPU architecture:
#   RTX 30xx (Ampere)       -> 86
#   RTX 40xx (Ada Lovelace) -> 89
#   RTX 50xx (Blackwell)    -> 120
#   Jetson Orin             -> 87
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA compute capability (e.g. 86, 89, 120)")

include_directories(include)

# ---------------------------------------------------------------------------
# Post 1: Fused Image Preprocessing
# ---------------------------------------------------------------------------
add_executable(bench_preprocess_naive     src/preprocess/naive.cu)
add_executable(bench_preprocess_fused     src/preprocess/fused.cu)
add_executable(bench_preprocess_optimized src/preprocess/optimized.cu)

foreach(target
    bench_preprocess_naive
    bench_preprocess_fused
    bench_preprocess_optimized)
    target_include_directories(${target} PRIVATE include)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
endforeach()

# ---------------------------------------------------------------------------
# Post 2: Bilinear Grid Sampling
# ---------------------------------------------------------------------------
add_executable(bench_bilinear_naive     src/bilinear/naive.cu)
add_executable(bench_bilinear_texture   src/bilinear/texture.cu)
add_executable(bench_bilinear_vec       src/bilinear/vectorized.cu)

foreach(target
    bench_bilinear_naive
    bench_bilinear_texture
    bench_bilinear_vec)
    target_include_directories(${target} PRIVATE include)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
endforeach()

# ---------------------------------------------------------------------------
# Post 3: Multi-Scale Deformable Attention  (files added as project grows)
# ---------------------------------------------------------------------------
# add_executable(bench_msda_naive         src/msda/naive.cu)
# add_executable(bench_msda_shared        src/msda/shared_mem.cu)
# add_executable(bench_msda_warp          src/msda/warp_reduction.cu)

# ---------------------------------------------------------------------------
# Post 4: MSDA Tensor Cores  (files added as project grows)
# ---------------------------------------------------------------------------
# add_executable(bench_msda_tc_fp16       src/msda_tc/fp16_values.cu)
# add_executable(bench_msda_tc_wmma       src/msda_tc/wmma_reduction.cu)
# add_executable(bench_msda_tc_fused      src/msda_tc/full_fp16_fused.cu)
