// preprocess.h — public API.
//
// Input : interleaved BGR uint8 frame(s) (OpenCV / camera layout, HWC).
// Output: planar RGB tensor(s) in NCHW layout, values in [0, 1], ready to be
//         bound directly as the input of a TensorRT / ONNX Runtime YOLO engine.
#pragma once

#include <cstdint>

#include "letterbox_math.h"

// ---------------------------------------------------------------------------
// CPU reference (single thread). Ground truth for every GPU version.
// ---------------------------------------------------------------------------
void preprocess_cpu(const uint8_t* src, const LetterboxParams& p, float* dst);

#if defined(LB_WITH_CUDA)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Scratch buffers used by the naive (multi-kernel) pipeline.
struct NaiveWorkspace {
    uint8_t* resized = nullptr;  // newW * newH * 3
    uint8_t* canvas  = nullptr;  // dstW * dstH * 3
};
cudaError_t naive_workspace_alloc(NaiveWorkspace& ws, const LetterboxParams& p);
void        naive_workspace_free(NaiveWorkspace& ws);

// Baseline: the classic "resize -> pad -> convert" pipeline, written the way
// it is usually ported from OpenCV. 1 memset + 2 kernels + 1 2D copy, with two
// uint8 round-trips through global memory.
cudaError_t preprocess_gpu_naive(const uint8_t* d_src, const LetterboxParams& p,
                                 NaiveWorkspace& ws, float* d_dst, cudaStream_t stream = 0);

// Fused: one kernel, one thread per output pixel. Reads the source once and
// writes each output element once. `batch` frames of identical size are laid
// out back to back (src pitch = srcStride * srcH, dst pitch = 3 * dstW * dstH).
cudaError_t preprocess_gpu_fused(const uint8_t* d_src, const LetterboxParams& p, float* d_dst,
                                 int batch = 1, cudaStream_t stream = 0);

// Same as fused, but writes FP16 for FP16 TensorRT engines (half the bytes out).
cudaError_t preprocess_gpu_fused_fp16(const uint8_t* d_src, const LetterboxParams& p,
                                      __half* d_dst, int batch = 1, cudaStream_t stream = 0);

// Fused + per-column coefficient cache in shared memory + 2 pixels per thread
// with vectorised float2 stores. Requires dstW to be even (falls back to the
// plain fused kernel otherwise).
cudaError_t preprocess_gpu_fused_vec2(const uint8_t* d_src, const LetterboxParams& p, float* d_dst,
                                      int batch = 1, cudaStream_t stream = 0);
#endif
