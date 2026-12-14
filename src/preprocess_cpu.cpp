// preprocess_cpu.cpp — single-threaded CPU reference.
#include "preprocess.h"

void preprocess_cpu(const uint8_t* src, const LetterboxParams& p, float* dst) {
    const size_t plane = static_cast<size_t>(p.dstW) * p.dstH;
    float* outR = dst;
    float* outG = dst + plane;
    float* outB = dst + 2 * plane;

    for (int y = 0; y < p.dstH; ++y) {
        for (int x = 0; x < p.dstW; ++x) {
            const RGBf v = letterbox_pixel(src, p, x, y);
            const size_t i = static_cast<size_t>(y) * p.dstW + x;
            outR[i] = v.r;
            outG[i] = v.g;
            outB[i] = v.b;
        }
    }
}
