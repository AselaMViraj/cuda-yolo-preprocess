#!/usr/bin/env python3
"""Check the reference implementation against OpenCV.

Builds the same letterbox tensor with cv2.resize(INTER_LINEAR) +
cv2.copyMakeBorder, runs build/dump_cpu on the same image, and compares.

OpenCV's INTER_LINEAR on uint8 uses fixed-point weights and rounds the result
to uint8, while this project interpolates in float, so differences of up to
about 1/255 are expected; anything larger means a geometry bug.

    python3 scripts/verify_opencv.py [--bin build/dump_cpu]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def opencv_letterbox(bgr, dst_w, dst_h, pad=114):
    h, w = bgr.shape[:2]
    r = min(dst_w / w, dst_h / h)
    new_w = min(dst_w, max(1, int(round(w * r))))
    new_h = min(dst_h, max(1, int(round(h * r))))
    pad_x, pad_y = (dst_w - new_w) // 2, (dst_h - new_h) // 2
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(resized, pad_y, dst_h - new_h - pad_y, pad_x,
                                dst_w - new_w - pad_x, cv2.BORDER_CONSTANT,
                                value=(pad, pad, pad))
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))  # CHW


def write_ppm(path, bgr):
    h, w = bgr.shape[:2]
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(bgr[:, :, ::-1]).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join("build", "dump_cpu"))
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    cases = [(1920, 1080, 640, 640), (1080, 1920, 640, 640), (3840, 2160, 640, 640),
             (1281, 719, 416, 416), (320, 240, 640, 640), (640, 480, 640, 640)]
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for (w, h, dw, dh) in cases:
            # Smooth image + noise: exercises both interpolation and edges.
            yy, xx = np.mgrid[0:h, 0:w]
            img = np.stack([xx * 255 // max(1, w - 1), yy * 255 // max(1, h - 1),
                            rng.integers(0, 256, (h, w))], axis=-1).astype(np.uint8)
            ppm, out = os.path.join(tmp, "in.ppm"), os.path.join(tmp, "out.bin")
            write_ppm(ppm, img)
            subprocess.run([args.bin, ppm, out, str(dw), str(dh)], check=True,
                           stdout=subprocess.DEVNULL)
            ours = np.fromfile(out, dtype=np.float32).reshape(3, dh, dw)
            ref = opencv_letterbox(img, dw, dh)
            err = np.abs(ours - ref)
            worst = max(worst, float(err.max()))
            print(f"{w:>4}x{h:<4} -> {dw}x{dh}: max |err| = {err.max() * 255:.3f}/255, "
                  f"mean = {err.mean() * 255:.4f}/255")

    ok = worst <= 1.0 / 255 + 1e-6
    print("PASS: matches OpenCV within 1/255" if ok else "FAIL: larger than 1/255")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
