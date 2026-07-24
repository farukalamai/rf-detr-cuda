<img width="1168" height="784" alt="RF-DETR-CUDA" src="https://github.com/user-attachments/assets/56047336-2c10-40e4-b1e9-6c34d2bbc8b7" />


From-scratch CUDA implementation of the compute-critical kernels in
[RF-DETR](https://github.com/roboflow/rf-detr) — a state-of-the-art
real-time object detector built on a DINOv2 backbone.

Each kernel is implemented in three tiers: naive → fused → optimized.
Every tier is benchmarked and the numbers are published in an accompanying
Medium blog series.

---

## Blog Series

| # | Part | Status |
|---|------|--------|
| 1 | Fused Image Preprocessing Kernel | ✅ |
| 2 | Bilinear Grid Sampling | ✅ |
| 3 | Multi-Scale Deformable Attention — the kernel RF-DETR ships without | 🔜 |
| 4 | MSDA with Tensor Cores (FP16 + WMMA) | 🔜 |

---

## Part 1 — Fused Image Preprocessing Kernel

Before RF-DETR can run inference, every input image must go through four steps:
bilinear resize → BGR→RGB → normalize → HWC→CHW transpose.

The naive approach launches 4 separate CUDA kernels with intermediate allocations.
The fused kernel collapses all 4 steps into a single pass: read the source image
once, compute everything in registers, write the output once.

**Key concepts covered:**
- Thread/block indexing for 2D images
- Kernel fusion — eliminating intermediate allocations
- `__ldg` read-only cache for input-only buffers
- Branchless arithmetic with `fmaxf` / `fminf`
- Host-side constant folding to reduce per-thread instruction count

---

## Part 2 — Bilinear Grid Sampling

Multi-Scale Deformable Attention samples feature maps at irregular fractional
coordinates — each decoder query attends to a different set of locations.
This post implements that primitive in three tiers, showing how memory access
patterns and thread assignment interact with GPU performance.

**Key concepts covered:**
- Irregular memory access and its cache behavior
- CUDA texture objects: `cudaTextureDesc`, `cudaFilterModeLinear`, `tex2DLayered`
- Hardware bilinear interpolation vs manual gather
- float4 vectorized loads and HWC layout for coalesced channel reads
- Thread assignment strategy: more threads = better occupancy

---

## Build

```sh
git clone https://github.com/your-username/rf-detr-cuda
cd rf-detr-cuda

# Replace 89 with your GPU's compute capability:
# RTX 30xx (Ampere) = 86 | RTX 40xx (Ada) = 89 | RTX 50xx (Blackwell) = 120
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j$(nproc)
```

---

## References

- [RF-DETR](https://github.com/roboflow/rf-detr)
- [RF-DETR CPP](https://github.com/infracv/rf-detr-cpp)
- [Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR)
