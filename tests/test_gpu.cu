// test_gpu.cu — every GPU variant vs the CPU reference, over awkward sizes.
#include <cstdio>
#include <vector>

#include "../tools/image_util.h"
#include "preprocess.h"

#define CUDA_OK(x)                                                                   \
    do {                                                                             \
        cudaError_t e_ = (x);                                                        \
        if (e_ != cudaSuccess) {                                                     \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
                        __LINE__);                                                   \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

struct Case { int srcW, srcH, dstW, dstH, batch; };

int main() {
    const Case cases[] = {
        {1920, 1080, 640, 640, 1},   // landscape, downscale
        {1080, 1920, 640, 640, 1},   // portrait
        {3840, 2160, 640, 640, 2},   // 4K, batch
        {640, 480, 640, 640, 1},     // only padding
        {320, 240, 640, 640, 1},     // upscale
        {1281, 719, 416, 416, 3},    // odd source, batch
        {1920, 1080, 641, 479, 1},   // odd destination (vec2 falls back)
        {5, 3, 64, 64, 1},           // tiny
    };

    // Tolerances: fused shares the exact CPU math (FMA contraction only);
    // fp16 is limited by half precision; naive rounds to uint8 twice.
    const double kTolFused = 1e-5, kTolHalf = 1e-3, kTolNaive = 0.6 / 255.0 + 1e-5;

    int failures = 0;
    for (const Case& c : cases) {
        const auto p = make_letterbox_params(c.srcW, c.srcH, c.dstW, c.dstH);
        const size_t srcBytes = static_cast<size_t>(c.srcW) * c.srcH * 3;
        const size_t outN = static_cast<size_t>(3) * c.dstW * c.dstH;

        std::vector<uint8_t> h_src(srcBytes * c.batch);
        std::vector<float> ref(outN * c.batch);
        for (int n = 0; n < c.batch; ++n) {
            auto f = make_test_frame(c.srcW, c.srcH, n + 1);
            std::copy(f.begin(), f.end(), h_src.begin() + n * srcBytes);
            preprocess_cpu(f.data(), p, ref.data() + n * outN);
        }

        uint8_t* d_src;
        float* d_out;
        __half* d_half;
        CUDA_OK(cudaMalloc(&d_src, h_src.size()));
        CUDA_OK(cudaMalloc(&d_out, ref.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_half, ref.size() * sizeof(__half)));
        CUDA_OK(cudaMemcpy(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice));

        std::vector<float> got(ref.size());
        std::vector<__half> gotHalf(ref.size());
        auto report = [&](const char* name, double err, double tol) {
            const bool ok = err <= tol;
            failures += !ok;
            std::printf("[%s] %-6s %4dx%-4d -> %3dx%-3d b=%d  max|err| = %.2e (tol %.1e)\n",
                        ok ? "PASS" : "FAIL", name, c.srcW, c.srcH, c.dstW, c.dstH, c.batch, err,
                        tol);
        };

        // fused fp32
        CUDA_OK(cudaMemset(d_out, 0xFF, ref.size() * sizeof(float)));  // poison
        CUDA_OK(preprocess_gpu_fused(d_src, p, d_out, c.batch));
        CUDA_OK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        report("fused", max_abs_diff(got.data(), ref.data(), ref.size()), kTolFused);

        // vec2
        CUDA_OK(cudaMemset(d_out, 0xFF, ref.size() * sizeof(float)));
        CUDA_OK(preprocess_gpu_fused_vec2(d_src, p, d_out, c.batch));
        CUDA_OK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        report("vec2", max_abs_diff(got.data(), ref.data(), ref.size()), kTolFused);

        // fp16
        CUDA_OK(preprocess_gpu_fused_fp16(d_src, p, d_half, c.batch));
        CUDA_OK(cudaMemcpy(gotHalf.data(), d_half, gotHalf.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(gotHalf[i]);
        report("fp16", max_abs_diff(got.data(), ref.data(), ref.size()), kTolHalf);

        // naive (single frame API)
        NaiveWorkspace ws;
        CUDA_OK(naive_workspace_alloc(ws, p));
        CUDA_OK(preprocess_gpu_naive(d_src, p, ws, d_out));
        CUDA_OK(cudaMemcpy(got.data(), d_out, outN * sizeof(float), cudaMemcpyDeviceToHost));
        report("naive", max_abs_diff(got.data(), ref.data(), outN), kTolNaive);
        naive_workspace_free(ws);

        cudaFree(d_src);
        cudaFree(d_out);
        cudaFree(d_half);
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASSED", failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
