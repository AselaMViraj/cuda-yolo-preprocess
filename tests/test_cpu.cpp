// test_cpu.cpp — property tests for the shared letterbox math. Runs anywhere.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../tools/image_util.h"
#include "preprocess.h"

static int g_failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            ++g_failures;                                   \
        }                                                   \
    } while (0)

// Same size in and out -> no resampling, output must equal input / 255 exactly.
static void test_identity() {
    const int w = 64, h = 48;
    auto img = make_test_frame(w, h);
    const auto p = make_letterbox_params(w, h, w, h);
    std::vector<float> out(3 * w * h);
    preprocess_cpu(img.data(), p, out.data());
    const size_t plane = w * h;
    const float k = 1.0f / 255.0f;  // same constant as the implementation
    for (size_t i = 0; i < plane; ++i) {
        CHECK(out[i] == img[i * 3 + 2] * k, "R mismatch at %zu", i);
        CHECK(out[plane + i] == img[i * 3 + 1] * k, "G mismatch at %zu", i);
        CHECK(out[2 * plane + i] == img[i * 3 + 0] * k, "B mismatch at %zu", i);
        if (g_failures) return;
    }
}

// A constant image stays constant after resizing (weights sum to 1).
static void test_constant() {
    const int w = 1920, h = 1080;
    std::vector<uint8_t> img(w * h * 3);
    for (size_t i = 0; i < img.size(); i += 3) { img[i] = 10; img[i + 1] = 200; img[i + 2] = 77; }
    const auto p = make_letterbox_params(w, h, 640, 640);
    std::vector<float> out(3 * 640 * 640);
    preprocess_cpu(img.data(), p, out.data());
    const size_t plane = 640 * 640;
    for (int y = p.padY; y < p.padY + p.newH; ++y) {
        for (int x = p.padX; x < p.padX + p.newW; ++x) {
            const size_t i = y * 640 + x;
            CHECK(std::fabs(out[i] - 77 / 255.0f) < 1e-6f, "R at %d,%d", x, y);
            CHECK(std::fabs(out[plane + i] - 200 / 255.0f) < 1e-6f, "G at %d,%d", x, y);
            CHECK(std::fabs(out[2 * plane + i] - 10 / 255.0f) < 1e-6f, "B at %d,%d", x, y);
            if (g_failures) return;
        }
    }
}

// 1920x1080 -> 640x640: resized to 640x360, 140 rows of padding top and bottom.
static void test_geometry_and_padding() {
    const auto p = make_letterbox_params(1920, 1080, 640, 640);
    CHECK(p.newW == 640 && p.newH == 360, "resized %dx%d", p.newW, p.newH);
    CHECK(p.padX == 0 && p.padY == 140, "pad %d,%d", p.padX, p.padY);

    auto img = make_test_frame(1920, 1080);
    std::vector<float> out(3 * 640 * 640);
    preprocess_cpu(img.data(), p, out.data());
    const float pad = 114 / 255.0f;
    for (int c = 0; c < 3; ++c) {
        CHECK(out[c * 640 * 640 + 0] == pad, "top-left pad, channel %d", c);
        CHECK(out[c * 640 * 640 + 639 * 640 + 639] == pad, "bottom-right pad, channel %d", c);
    }

    // Portrait frame pads left/right instead.
    const auto q = make_letterbox_params(720, 1280, 640, 640);
    CHECK(q.newH == 640 && q.newW == 360 && q.padX == 140 && q.padY == 0,
          "portrait %dx%d pad %d,%d", q.newW, q.newH, q.padX, q.padY);
}

// Upscaling a tiny image must not read out of bounds and stays in [0, 1].
static void test_upscale_bounds() {
    for (int s : {1, 2, 3, 7}) {
        auto img = make_test_frame(s, s + 1);
        const auto p = make_letterbox_params(s, s + 1, 640, 640);
        std::vector<float> out(3 * 640 * 640);
        preprocess_cpu(img.data(), p, out.data());
        for (float v : out) {
            CHECK(v >= 0.0f && v <= 1.0f, "value %f out of range (src %dx%d)", v, s, s + 1);
            if (g_failures) return;
        }
    }
}

int main() {
    struct { const char* name; void (*fn)(); } tests[] = {
        {"identity", test_identity},
        {"constant", test_constant},
        {"geometry_and_padding", test_geometry_and_padding},
        {"upscale_bounds", test_upscale_bounds},
    };
    for (auto& t : tests) {
        const int before = g_failures;
        t.fn();
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", t.name);
    }
    return g_failures ? 1 : 0;
}
