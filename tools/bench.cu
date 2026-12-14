// bench.cu — timing for CPU reference vs naive / fused / vec2 / fp16 GPU paths,
// plus an end-to-end test (pinned host frame -> GPU tensor) with 1 vs 2 streams.
//
//   bench [--dst 640] [--iters 500] [--batch 1] [--sizes 1280x720,1920x1080]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "image_util.h"
#include "preprocess.h"

#define CUDA_OK(x)                                                                   \
    do {                                                                             \
        cudaError_t e_ = (x);                                                        \
        if (e_ != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                         __FILE__, __LINE__);                                        \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

struct Size { int w, h; };

static std::vector<Size> parse_sizes(const std::string& s) {
    std::vector<Size> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(',', pos);
        if (end == std::string::npos) end = s.size();
        int w = 0, h = 0;
        if (std::sscanf(s.substr(pos, end - pos).c_str(), "%dx%d", &w, &h) == 2) out.push_back({w, h});
        pos = end + 1;
    }
    return out;
}

// Average GPU time of `fn` in milliseconds, measured with CUDA events.
template <typename F>
static float time_gpu_ms(F fn, int iters, cudaStream_t stream = 0) {
    for (int i = 0; i < 20; ++i) fn();  // warm-up (clocks, caches, lazy init)
    cudaEvent_t a, b;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    CUDA_OK(cudaEventRecord(a, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_OK(cudaEventRecord(b, stream));
    CUDA_OK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

int main(int argc, char** argv) {
    int dst = 640, iters = 500, batch = 1;
    std::string sizesArg = "640x480,1280x720,1920x1080,3840x2160";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dst" && i + 1 < argc) dst = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--sizes" && i + 1 < argc) sizesArg = argv[++i];
        else {
            std::printf("usage: %s [--dst N] [--iters N] [--batch N] [--sizes WxH,WxH]\n", argv[0]);
            return 2;
        }
    }

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s | %d SMs | CC %d.%d | dst %dx%d | batch %d | %d iters\n\n", prop.name,
                prop.multiProcessorCount, prop.major, prop.minor, dst, dst, batch, iters);

    std::printf("Kernel time per batch (ms, lower is better)\n");
    std::printf("%-11s %9s %9s %9s %9s %9s %10s %10s\n", "source", "CPU ref", "naive", "fused",
                "vec2", "fp16", "fused/CPU", "fused/naive");

    for (const Size& s : parse_sizes(sizesArg)) {
        const auto p = make_letterbox_params(s.w, s.h, dst, dst);
        const size_t srcBytes = static_cast<size_t>(s.w) * s.h * 3;
        const size_t outN = static_cast<size_t>(3) * dst * dst;

        std::vector<uint8_t> frame = make_test_frame(s.w, s.h);
        std::vector<uint8_t> h_src(srcBytes * batch);
        for (int n = 0; n < batch; ++n) std::memcpy(&h_src[n * srcBytes], frame.data(), srcBytes);

        // CPU reference (single thread), timed with a wall clock.
        std::vector<float> ref(outN);
        const int cpuIters = 10;
        preprocess_cpu(frame.data(), p, ref.data());  // warm-up (page faults, CPU clocks)
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cpuIters; ++i)
            for (int n = 0; n < batch; ++n) preprocess_cpu(frame.data(), p, ref.data());
        auto t1 = std::chrono::steady_clock::now();
        const double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / cpuIters;

        uint8_t* d_src;
        float* d_out;
        __half* d_half;
        CUDA_OK(cudaMalloc(&d_src, h_src.size()));
        CUDA_OK(cudaMalloc(&d_out, outN * batch * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_half, outN * batch * sizeof(__half)));
        CUDA_OK(cudaMemcpy(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice));
        NaiveWorkspace ws;
        CUDA_OK(naive_workspace_alloc(ws, p));

        // The naive API handles one frame per call, so loop over the batch.
        const float naiveMs = time_gpu_ms([&] {
            for (int n = 0; n < batch; ++n)
                preprocess_gpu_naive(d_src + n * srcBytes, p, ws, d_out + n * outN);
        }, iters);
        const float fusedMs = time_gpu_ms([&] { preprocess_gpu_fused(d_src, p, d_out, batch); }, iters);
        const float vec2Ms = time_gpu_ms([&] { preprocess_gpu_fused_vec2(d_src, p, d_out, batch); }, iters);
        const float halfMs = time_gpu_ms([&] { preprocess_gpu_fused_fp16(d_src, p, d_half, batch); }, iters);
        CUDA_OK(cudaGetLastError());

        // Sanity check so a broken build can't report fast-but-wrong numbers.
        std::vector<float> got(outN);
        CUDA_OK(preprocess_gpu_fused(d_src, p, d_out, 1));
        CUDA_OK(cudaMemcpy(got.data(), d_out, outN * sizeof(float), cudaMemcpyDeviceToHost));
        const double err = max_abs_diff(got.data(), ref.data(), outN);

        char label[32];
        std::snprintf(label, sizeof(label), "%dx%d", s.w, s.h);
        std::printf("%-11s %9.3f %9.3f %9.3f %9.3f %9.3f %9.0fx %9.2fx%s\n", label, cpuMs, naiveMs,
                    fusedMs, vec2Ms, halfMs, cpuMs / fusedMs, naiveMs / fusedMs,
                    err > 1e-5 ? "   <-- MISMATCH" : "");

        naive_workspace_free(ws);
        cudaFree(d_src);
        cudaFree(d_out);
        cudaFree(d_half);
    }

    // -----------------------------------------------------------------------
    // End-to-end: host frame (pinned) -> H2D copy -> fused kernel, 1080p.
    // With 2 streams, the copy of frame i+1 overlaps the kernel of frame i.
    // (On Jetson the CPU and GPU share DRAM, so in a real pipeline you would
    // skip this copy and use pinned/managed zero-copy memory instead.)
    // -----------------------------------------------------------------------
    {
        const int W = 1920, H = 1080, frames = 200;
        const auto p = make_letterbox_params(W, H, dst, dst);
        const size_t srcBytes = static_cast<size_t>(W) * H * 3;
        const size_t outN = static_cast<size_t>(3) * dst * dst;

        uint8_t* h_pinned;
        CUDA_OK(cudaMallocHost(&h_pinned, srcBytes * 2));
        auto f = make_test_frame(W, H);
        std::memcpy(h_pinned, f.data(), srcBytes);
        std::memcpy(h_pinned + srcBytes, f.data(), srcBytes);

        uint8_t* d_src[2];
        float* d_out[2];
        cudaStream_t st[2];
        for (int k = 0; k < 2; ++k) {
            CUDA_OK(cudaMalloc(&d_src[k], srcBytes));
            CUDA_OK(cudaMalloc(&d_out[k], outN * sizeof(float)));
            CUDA_OK(cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking));
        }

        auto run = [&](int nStreams) {
            for (int i = 0; i < frames; ++i) {
                const int k = i % nStreams;
                CUDA_OK(cudaMemcpyAsync(d_src[k], h_pinned + k * srcBytes, srcBytes,
                                        cudaMemcpyHostToDevice, st[k]));
                CUDA_OK(preprocess_gpu_fused(d_src[k], p, d_out[k], 1, st[k]));
            }
            CUDA_OK(cudaDeviceSynchronize());
        };

        std::printf("\nEnd-to-end 1920x1080 host frame -> %dx%d tensor (%d frames)\n", dst, dst, frames);
        for (int nStreams : {1, 2}) {
            run(nStreams);  // warm-up
            auto t0 = std::chrono::steady_clock::now();
            run(nStreams);
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  %d stream%s: %7.3f ms/frame  (%6.0f FPS)\n", nStreams,
                        nStreams > 1 ? "s" : " ", ms / frames, 1000.0 * frames / ms);
        }

        for (int k = 0; k < 2; ++k) {
            cudaFree(d_src[k]);
            cudaFree(d_out[k]);
            cudaStreamDestroy(st[k]);
        }
        cudaFreeHost(h_pinned);
    }
    return 0;
}
