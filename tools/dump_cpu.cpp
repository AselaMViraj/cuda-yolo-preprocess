// dump_cpu.cpp — run the CPU reference on a PPM image and write the NCHW float
// tensor to disk. Used by scripts/verify_opencv.py; needs no GPU.
//
//   dump_cpu <in.ppm> <out.bin> [dstW dstH]
#include <cstdio>
#include <cstdlib>

#include "image_util.h"
#include "preprocess.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <in.ppm> <out.bin> [dstW dstH]\n", argv[0]);
        return 2;
    }
    const int dstW = argc > 3 ? std::atoi(argv[3]) : 640;
    const int dstH = argc > 4 ? std::atoi(argv[4]) : 640;

    std::vector<uint8_t> img;
    int w = 0, h = 0;
    if (!load_ppm_bgr(argv[1], img, w, h)) {
        std::fprintf(stderr, "failed to read %s (binary P6 PPM expected)\n", argv[1]);
        return 1;
    }

    const LetterboxParams p = make_letterbox_params(w, h, dstW, dstH);
    std::vector<float> out(static_cast<size_t>(3) * dstW * dstH);
    preprocess_cpu(img.data(), p, out.data());

    if (!save_raw(argv[2], out.data(), out.size() * sizeof(float))) return 1;
    std::printf("%dx%d -> %dx%d (resized %dx%d, pad %d,%d)\n", w, h, dstW, dstH, p.newW, p.newH,
                p.padX, p.padY);
    return 0;
}
