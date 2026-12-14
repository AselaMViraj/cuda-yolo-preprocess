// preprocess_gpu.cu — CUDA implementations.
//
//   naive  : memset + resize kernel + 2D copy + convert kernel (4 operations,
//            two uint8 round-trips through global memory)
//   fused  : one kernel, one thread per output pixel, float32 or fp16 output
//   vec2   : fused + shared-memory cache of per-column coefficients +
//            2 pixels per thread with float2 stores
#include "preprocess.h"

namespace {

constexpr int kBlockX = 32;  // one warp across x -> coalesced plane writes
constexpr int kBlockY = 8;

// ---------------------------------------------------------------------------
// Naive pipeline kernels
// ---------------------------------------------------------------------------

// Step 1: bilinear resize, BGR uint8 -> BGR uint8 (newW x newH).
__global__ void resize_bgr_u8_kernel(const uint8_t* __restrict__ src, LetterboxParams p,
                                     uint8_t* __restrict__ resized) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.newW || y >= p.newH) return;

    int x0, x1, y0, y1;
    float wx, wy;
    lb_coord(x, p.scaleX, p.srcW, x0, x1, wx);
    lb_coord(y, p.scaleY, p.srcH, y0, y1, wy);
    const RGBf v = lb_blend(src, p, x0, x1, wx, y0, y1, wy);

    uint8_t* out = resized + (static_cast<size_t>(y) * p.newW + x) * 3;
    out[0] = static_cast<uint8_t>(__float2int_rn(v.b * 255.0f));
    out[1] = static_cast<uint8_t>(__float2int_rn(v.g * 255.0f));
    out[2] = static_cast<uint8_t>(__float2int_rn(v.r * 255.0f));
}

// Step 3: BGR HWC uint8 -> RGB CHW float in [0, 1].
__global__ void hwc_bgr_to_chw_rgb_kernel(const uint8_t* __restrict__ canvas, int w, int h,
                                          float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t i = static_cast<size_t>(y) * w + x;
    const size_t plane = static_cast<size_t>(w) * h;
    const uint8_t* px = canvas + i * 3;
    constexpr float kInv255 = 1.0f / 255.0f;
    dst[i]             = px[2] * kInv255;
    dst[plane + i]     = px[1] * kInv255;
    dst[2 * plane + i] = px[0] * kInv255;
}

// ---------------------------------------------------------------------------
// Fused kernel
// ---------------------------------------------------------------------------

template <typename T> __device__ __forceinline__ T to_out(float v);
template <> __device__ __forceinline__ float  to_out<float>(float v)  { return v; }
template <> __device__ __forceinline__ __half to_out<__half>(float v) { return __float2half_rn(v); }

template <typename OutT>
__global__ void letterbox_fused_kernel(const uint8_t* __restrict__ src, LetterboxParams p,
                                       OutT* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.dstW || y >= p.dstH) return;

    const int n = blockIdx.z;  // batch index
    const size_t plane = static_cast<size_t>(p.dstW) * p.dstH;
    const uint8_t* frame = src + static_cast<size_t>(n) * p.srcStride * p.srcH;
    OutT* out = dst + static_cast<size_t>(n) * 3 * plane;

    const RGBf v = letterbox_pixel(frame, p, x, y);

    // Neighbouring threads write neighbouring addresses in each plane,
    // so every store instruction is fully coalesced.
    const size_t i = static_cast<size_t>(y) * p.dstW + x;
    out[i]             = to_out<OutT>(v.r);
    out[plane + i]     = to_out<OutT>(v.g);
    out[2 * plane + i] = to_out<OutT>(v.b);
}

// ---------------------------------------------------------------------------
// Fused + coefficient cache + 2 pixels / thread
// ---------------------------------------------------------------------------

constexpr int kVecCols = 2 * kBlockX;  // output columns covered by one block

__global__ void __launch_bounds__(kBlockX * kBlockY)
letterbox_fused_vec2_kernel(const uint8_t* __restrict__ src, LetterboxParams p,
                            float* __restrict__ dst) {
    // Every row of the block uses the same horizontal coefficients, so compute
    // them once per block instead of once per pixel.
    __shared__ int   s_x0[kVecCols];
    __shared__ int   s_x1[kVecCols];
    __shared__ float s_wx[kVecCols];

    const int colBase = blockIdx.x * kVecCols;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < kVecCols) {
        const int ix = colBase + tid - p.padX;
        if (ix >= 0 && ix < p.newW) {
            int x0, x1;
            float wx;
            lb_coord(ix, p.scaleX, p.srcW, x0, x1, wx);
            s_x0[tid] = x0;
            s_x1[tid] = x1;
            s_wx[tid] = wx;
        } else {
            s_x0[tid] = -1;  // marks a padding column
        }
    }
    __syncthreads();  // no early return before this point

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int local = 2 * threadIdx.x;
    const int x = colBase + local;
    if (y >= p.dstH || x >= p.dstW) return;

    const int n = blockIdx.z;
    const size_t plane = static_cast<size_t>(p.dstW) * p.dstH;
    const uint8_t* frame = src + static_cast<size_t>(n) * p.srcStride * p.srcH;
    float* out = dst + static_cast<size_t>(n) * 3 * plane;

    const float pad = p.padValue;
    RGBf v[2] = {{pad, pad, pad}, {pad, pad, pad}};

    const int iy = y - p.padY;
    if (iy >= 0 && iy < p.newH) {
        int y0, y1;
        float wy;
        lb_coord(iy, p.scaleY, p.srcH, y0, y1, wy);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c = local + k;
            if (s_x0[c] >= 0) {
                v[k] = lb_blend(frame, p, s_x0[c], s_x1[c], s_wx[c], y0, y1, wy);
            }
        }
    }

    // dstW is even, so x is even and every plane offset is 8-byte aligned.
    const size_t i = static_cast<size_t>(y) * p.dstW + x;
    reinterpret_cast<float2*>(out + i)[0]             = make_float2(v[0].r, v[1].r);
    reinterpret_cast<float2*>(out + plane + i)[0]     = make_float2(v[0].g, v[1].g);
    reinterpret_cast<float2*>(out + 2 * plane + i)[0] = make_float2(v[0].b, v[1].b);
}

dim3 grid_for(int w, int h, int batch = 1) {
    return dim3((w + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY, batch);
}

}  // namespace

// ---------------------------------------------------------------------------
// Host wrappers
// ---------------------------------------------------------------------------

cudaError_t naive_workspace_alloc(NaiveWorkspace& ws, const LetterboxParams& p) {
    cudaError_t e = cudaMalloc(&ws.resized, static_cast<size_t>(p.newW) * p.newH * 3);
    if (e != cudaSuccess) return e;
    return cudaMalloc(&ws.canvas, static_cast<size_t>(p.dstW) * p.dstH * 3);
}

void naive_workspace_free(NaiveWorkspace& ws) {
    cudaFree(ws.resized);
    cudaFree(ws.canvas);
    ws = {};
}

cudaError_t preprocess_gpu_naive(const uint8_t* d_src, const LetterboxParams& p,
                                 NaiveWorkspace& ws, float* d_dst, cudaStream_t stream) {
    const dim3 block(kBlockX, kBlockY);

    resize_bgr_u8_kernel<<<grid_for(p.newW, p.newH), block, 0, stream>>>(d_src, p, ws.resized);

    const size_t canvasBytes = static_cast<size_t>(p.dstW) * p.dstH * 3;
    cudaError_t e = cudaMemsetAsync(ws.canvas, 114, canvasBytes, stream);
    if (e != cudaSuccess) return e;

    uint8_t* roi = ws.canvas + (static_cast<size_t>(p.padY) * p.dstW + p.padX) * 3;
    e = cudaMemcpy2DAsync(roi, p.dstW * 3, ws.resized, p.newW * 3, p.newW * 3, p.newH,
                          cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;

    hwc_bgr_to_chw_rgb_kernel<<<grid_for(p.dstW, p.dstH), block, 0, stream>>>(
        ws.canvas, p.dstW, p.dstH, d_dst);
    return cudaGetLastError();
}

cudaError_t preprocess_gpu_fused(const uint8_t* d_src, const LetterboxParams& p, float* d_dst,
                                 int batch, cudaStream_t stream) {
    letterbox_fused_kernel<float><<<grid_for(p.dstW, p.dstH, batch), dim3(kBlockX, kBlockY), 0,
                                    stream>>>(d_src, p, d_dst);
    return cudaGetLastError();
}

cudaError_t preprocess_gpu_fused_fp16(const uint8_t* d_src, const LetterboxParams& p,
                                      __half* d_dst, int batch, cudaStream_t stream) {
    letterbox_fused_kernel<__half><<<grid_for(p.dstW, p.dstH, batch), dim3(kBlockX, kBlockY), 0,
                                     stream>>>(d_src, p, d_dst);
    return cudaGetLastError();
}

cudaError_t preprocess_gpu_fused_vec2(const uint8_t* d_src, const LetterboxParams& p, float* d_dst,
                                      int batch, cudaStream_t stream) {
    if (p.dstW % 2 != 0) return preprocess_gpu_fused(d_src, p, d_dst, batch, stream);

    const dim3 grid((p.dstW + kVecCols - 1) / kVecCols, (p.dstH + kBlockY - 1) / kBlockY, batch);
    letterbox_fused_vec2_kernel<<<grid, dim3(kBlockX, kBlockY), 0, stream>>>(d_src, p, d_dst);
    return cudaGetLastError();
}
