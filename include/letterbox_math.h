// letterbox_math.h
//
// Per-pixel math for YOLO-style letterbox preprocessing, shared between the
// CPU reference and the CUDA kernels. Because both paths call the *same*
// function, the GPU result can be checked against the CPU result with a very
// tight tolerance (only FMA contraction differs).
//
// Pipeline for one output pixel (x, y) of a dstW x dstH canvas:
//   1. If (x, y) falls in the padding border -> pad colour (114 / 255).
//   2. Otherwise map it back to source coordinates (OpenCV INTER_LINEAR
//      half-pixel convention) and bilinearly sample the BGR uint8 source.
//   3. Swap BGR -> RGB and scale to [0, 1].
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define LB_HD __host__ __device__ __forceinline__
#define LB_UNROLL _Pragma("unroll")
#else
#define LB_HD inline
#define LB_UNROLL
#endif

struct LetterboxParams {
    int   srcW, srcH;      // source frame size (pixels)
    int   srcStride;       // bytes per source row (>= srcW * 3)
    int   dstW, dstH;      // network input size, e.g. 640 x 640
    int   newW, newH;      // size of the resized image inside the canvas
    int   padX, padY;      // top-left corner of the resized image
    float scaleX, scaleY;  // source pixels per resized pixel
    float padValue;        // normalised pad value
};

// Host-side setup. Keeps aspect ratio, centres the image, pads with `pad`.
inline LetterboxParams make_letterbox_params(int srcW, int srcH, int dstW, int dstH,
                                             int srcStride = 0, int pad = 114) {
    LetterboxParams p{};
    p.srcW = srcW;
    p.srcH = srcH;
    p.srcStride = srcStride > 0 ? srcStride : srcW * 3;
    p.dstW = dstW;
    p.dstH = dstH;

    const float r = std::min(static_cast<float>(dstW) / srcW,
                             static_cast<float>(dstH) / srcH);
    p.newW = std::min(dstW, std::max(1, static_cast<int>(std::lround(srcW * r))));
    p.newH = std::min(dstH, std::max(1, static_cast<int>(std::lround(srcH * r))));
    p.padX = (dstW - p.newW) / 2;
    p.padY = (dstH - p.newH) / 2;
    p.scaleX = static_cast<float>(srcW) / p.newW;
    p.scaleY = static_cast<float>(srcH) / p.newH;
    p.padValue = pad / 255.0f;
    return p;
}

struct RGBf {
    float r, g, b;
};

// Bilinear source coordinate in OpenCV's INTER_LINEAR convention.
// Returns the left/top index i0, right/bottom index i1 and the weight of i1.
LB_HD void lb_coord(int i, float scale, int srcSize, int& i0, int& i1, float& w) {
    float s = (i + 0.5f) * scale - 0.5f;
    if (s < 0.0f) s = 0.0f;
    i0 = static_cast<int>(s);              // floor, s >= 0
    if (i0 >= srcSize - 1) {               // right/bottom edge: no blending
        i0 = srcSize - 1;
        i1 = srcSize - 1;
        w  = 0.0f;
        return;
    }
    i1 = i0 + 1;
    w  = s - static_cast<float>(i0);
}

// Bilinear blend of the four BGR neighbours, given precomputed coefficients.
// Split out so kernels can cache the per-column (x0, x1, wx) terms.
LB_HD RGBf lb_blend(const uint8_t* src, const LetterboxParams& p,
                    int x0, int x1, float wx, int y0, int y1, float wy) {
    const uint8_t* row0 = src + static_cast<size_t>(y0) * p.srcStride;
    const uint8_t* row1 = src + static_cast<size_t>(y1) * p.srcStride;
    const int c0 = x0 * 3;
    const int c1 = x1 * 3;

    float v[3];
LB_UNROLL
    for (int c = 0; c < 3; ++c) {
        const float top = row0[c0 + c] + wx * (static_cast<float>(row0[c1 + c]) - row0[c0 + c]);
        const float bot = row1[c0 + c] + wx * (static_cast<float>(row1[c1 + c]) - row1[c0 + c]);
        v[c] = top + wy * (bot - top);
    }

    constexpr float kInv255 = 1.0f / 255.0f;
    // Source is BGR: v[0] = B, v[1] = G, v[2] = R.
    return {v[2] * kInv255, v[1] * kInv255, v[0] * kInv255};
}

// Value of output pixel (x, y) as normalised RGB.
LB_HD RGBf letterbox_pixel(const uint8_t* src, const LetterboxParams& p, int x, int y) {
    const int ix = x - p.padX;
    const int iy = y - p.padY;
    if (ix < 0 || iy < 0 || ix >= p.newW || iy >= p.newH) {
        return {p.padValue, p.padValue, p.padValue};
    }

    int x0, x1, y0, y1;
    float wx, wy;
    lb_coord(ix, p.scaleX, p.srcW, x0, x1, wx);
    lb_coord(iy, p.scaleY, p.srcH, y0, y1, wy);
    return lb_blend(src, p, x0, x1, wx, y0, y1, wy);
}
