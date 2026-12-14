# cuda-yolo-preprocess

Fused CUDA kernels for **YOLO letterbox preprocessing**: camera frame (BGR uint8, HWC)
→ network input tensor (RGB float32/fp16, NCHW, `[0, 1]`) in a **single kernel
launch**, checked against a CPU reference and OpenCV.

![CI](https://github.com/AselaMViraj/cuda-yolo-preprocess/actions/workflows/ci.yml/badge.svg)

## Why

In real-time detection pipelines (multi-camera sports tracking on Jetson AGX Orin, in my
case), inference runs on the GPU through TensorRT, but preprocessing is often still the
usual OpenCV chain: `resize → copyMakeBorder → cvtColor → convertTo → split to CHW`.
Each of those steps reads and writes the full image again. On the CPU this costs
milliseconds per frame per camera. A straightforward GPU port still runs four separate
operations with intermediate buffers.

The fix is to do the whole thing per output pixel in one pass: every thread works out
where its pixel comes from, samples the source, and writes the final value straight into
the tensor the engine consumes.

```
            naive GPU pipeline                         fused kernel
 src ─► resize ─► u8 buf ─► memset+copy ─► u8 canvas      src ─► [letterbox + bilinear +
        ─► convert/transpose ─► tensor                            BGR→RGB + /255 + HWC→CHW] ─► tensor
 4 operations, 2 intermediate round-trips               1 launch, no intermediates
```

## What's inside

| Path | Description |
|---|---|
| `include/letterbox_math.h` | Per-pixel math as `__host__ __device__` functions, **shared by the CPU and GPU code**, so the GPU output can be checked against the CPU to ~1e-6 |
| `src/preprocess_cpu.cpp` | Single-threaded CPU reference |
| `src/preprocess_gpu.cu` | `naive`, `fused`, `fused_fp16`, `fused_vec2` implementations |
| `tests/test_cpu.cpp` | Property tests: identity, constant image, padding geometry, upscale bounds |
| `tests/test_gpu.cu` | Every GPU variant vs CPU reference on awkward sizes (odd dims, portrait, 4K, tiny, batch > 1) |
| `scripts/verify_opencv.py` | Compares the reference against `cv2.resize` + `cv2.copyMakeBorder` |
| `tools/bench.cu` | Kernel timings (CUDA events) + end-to-end transfer test with 1 vs 2 streams |

### The kernels

**`naive`**: the baseline, the way the OpenCV chain usually gets ported: bilinear
resize kernel → `cudaMemsetAsync(114)` canvas → `cudaMemcpy2DAsync` into the ROI →
BGR-HWC to RGB-CHW float kernel.

**`fused`**: one thread per output pixel, 32×8 blocks, `blockIdx.z` = batch index.
- Padding pixels exit after writing a constant and never touch the source.
- Uses the OpenCV `INTER_LINEAR` half-pixel convention with edge clamping, so the output
  matches what the model saw during training.
- A warp covers 32 consecutive `x`, so every store into the R, G and B planes is a
  fully coalesced 128-byte transaction, even though the source is interleaved.
- Interpolates in float instead of rounding to uint8 in between, so it is *more* accurate
  than the multi-step chain.

**`fused_fp16`**: same kernel templated on the output type, writing `__half` for FP16
TensorRT engines. That halves the output bytes, which is most of the DRAM traffic when
downscaling.

**`fused_vec2`**: every row of a block needs the same horizontal coefficients
`(x0, x1, wx)`, so the block computes them once into shared memory (768 B) and each
thread then handles 2 adjacent pixels with `float2` stores. This reduces per-pixel
integer math and the number of store instructions. It falls back to `fused` when
`dstW` is odd.

Register usage on sm_87 (Orin), from `-Xptxas -v`: fused 36, fp16 34, vec2 38 (+768 B
smem). All are well under the limit for full occupancy at 256 threads/block.

## Correctness

```
$ ./build/test_cpu
[PASS] identity
[PASS] constant
[PASS] geometry_and_padding
[PASS] upscale_bounds

$ python3 scripts/verify_opencv.py
1920x1080 -> 640x640: max |err| = 0.000/255, mean = 0.0000/255
1080x1920 -> 640x640: max |err| = 0.000/255, mean = 0.0000/255
3840x2160 -> 640x640: max |err| = 0.500/255, mean = 0.0632/255
1281x719  -> 416x416: max |err| = 0.814/255, mean = 0.0811/255
 320x240  -> 640x640: max |err| = 0.625/255, mean = 0.1807/255
 640x480  -> 640x640: max |err| = 0.000/255, mean = 0.0000/255
PASS: matches OpenCV within 1/255
```

The remaining sub-1/255 differences are expected: OpenCV's uint8 `INTER_LINEAR` uses
11-bit fixed-point weights and rounds to uint8, while this code interpolates in float.

`test_gpu` then checks each GPU kernel against the CPU reference. Tolerances: 1e-5 for
fused/vec2 (same math, only FMA contraction differs), 1e-3 for fp16, 0.6/255 for naive
(which rounds to uint8 in the middle).

## Build & run

Requires CUDA ≥ 11 and CMake ≥ 3.18.

```bash
git clone https://github.com/AselaMViraj/cuda-yolo-preprocess
cd cuda-yolo-preprocess
cmake -S . -B build              # add -DCMAKE_CUDA_ARCHITECTURES=87 on Jetson Orin
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench                    # --dst 640 --batch 4 --sizes 1920x1080,3840x2160
```

There's no GPU on the CI runners, so CI checks the CPU reference against OpenCV and
compiles all CUDA targets for sm_75/86/87/89. Without CUDA you can still build the reference
and tests with `-DLB_CPU_ONLY=ON`.

## Benchmarks

Kernel time per frame for 640×640 output, in ms, measured with CUDA events and averaged
over 500 iterations after warm-up. The CPU reference is single-threaded `-O3`.

<!-- Fill in from `./build/bench` on your hardware -->

| GPU | Source | CPU ref | naive | fused | vec2 | fp16 | fused vs naive |
|---|---|---|---|---|---|---|---|
| Jetson AGX Orin | 1920×1080 | | | | | | |
| Jetson AGX Orin | 3840×2160 | | | | | | |
| RTX ____ | 1920×1080 | | | | | | |

End-to-end, pinned host 1080p frame → H2D → fused kernel:

| GPU | 1 stream (ms/frame) | 2 streams (ms/frame) |
|---|---|---|
| | | |

On discrete GPUs the H2D copy (6.2 MB per 1080p frame) costs more than the kernel. With
two streams, frame *i+1* is uploaded while frame *i* is processed. On Jetson, CPU and GPU
share DRAM, so a real pipeline skips the copy and uses zero-copy (pinned/mapped) buffers.

### Profiling

```bash
nsys profile -o prep ./build/bench --sizes 1920x1080
ncu --kernel-name regex:letterbox --section SpeedOfLight --section MemoryWorkloadAnalysis \
    ./build/bench --sizes 1920x1080 --iters 5
```

## Roadmap

- [ ] NV12 / YUV420 input, directly from NVDEC or the Jetson camera ISP (skips the BGR conversion)
- [ ] Texture-object path using hardware bilinear filtering (fewer instructions, but only 8-bit weight precision)
- [ ] Per-frame different source sizes in one batched launch (multi-camera)
- [ ] TensorRT + CUDA Graph example: capture preprocess → inference → decode once, replay per frame
- [ ] WebGPU (WGSL compute shader) port of the fused kernel

## License

MIT
