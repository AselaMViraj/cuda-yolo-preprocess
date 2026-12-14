// image_util.h — tiny dependency-free helpers: synthetic test frames + PPM I/O.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Deterministic BGR test frame: smooth gradients + hash noise, so that both
// smooth areas and sharp edges are exercised by the bilinear filter.
inline std::vector<uint8_t> make_test_frame(int w, int h, uint32_t seed = 1) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint32_t s = (x * 73856093u) ^ (y * 19349663u) ^ (seed * 83492791u);
            s ^= s >> 13;
            s *= 0x5bd1e995u;
            s ^= s >> 15;
            uint8_t* px = &img[(static_cast<size_t>(y) * w + x) * 3];
            px[0] = static_cast<uint8_t>((x * 255) / std::max(1, w - 1));                 // B
            px[1] = static_cast<uint8_t>((y * 255) / std::max(1, h - 1));                 // G
            px[2] = static_cast<uint8_t>(((x / 16 + y / 16) % 2) ? (s & 0xFF) : 40);       // R
        }
    }
    return img;
}

// Binary PPM (P6). PPM stores RGB; we convert to BGR to match OpenCV frames.
inline bool load_ppm_bgr(const std::string& path, std::vector<uint8_t>& bgr, int& w, int& h) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[3] = {0};
    int maxval = 0;
    bool ok = std::fscanf(f, "%2s %d %d %d", magic, &w, &h, &maxval) == 4 &&
              std::string(magic) == "P6" && maxval == 255;
    if (ok) {
        std::fgetc(f);  // single whitespace after header
        bgr.resize(static_cast<size_t>(w) * h * 3);
        ok = std::fread(bgr.data(), 1, bgr.size(), f) == bgr.size();
        for (size_t i = 0; ok && i < bgr.size(); i += 3) std::swap(bgr[i], bgr[i + 2]);
    }
    std::fclose(f);
    return ok;
}

inline bool save_raw(const std::string& path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    std::fclose(f);
    return ok;
}

inline double max_abs_diff(const float* a, const float* b, size_t n, size_t* where = nullptr) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (d > m) {
            m = d;
            if (where) *where = i;
        }
    }
    return m;
}
