#!/usr/bin/env python3
"""Track 2: Python OpenCV (cv2) + NumPy steady-state benchmark.

Runs zero-pollution via `uv run --with opencv-python-headless --with numpy python bench_cv2.py`
and emits the exact same JSON schema as `rustcv-runner` and `cpp/bench_opencv.cpp`.

Note: Python cv2 invocations incur a small (~0.5-3 us) CPython C-API + GIL transition boundary
overhead. This script also measures and records that empty call-boundary overhead transparently
so micro-kernels (<20 us) can be interpreted accurately alongside Track 1 (native C++).
All operators except `cv2.dnn.blobFromImage` (whose Python binding lacks a `dst` parameter)
reuse pre-allocated destination arrays for 0-allocation steady-state parity.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Callable

import cv2
import numpy as np

RESOLUTIONS = [("640x480", 640, 480), ("1280x720", 1280, 720)]


def make_pattern_bgr(width: int, height: int) -> np.ndarray:
    """Bit-identical deterministic BGR image matching `rustcv-runner` and `bench_opencv.cpp`."""
    r = np.arange(height, dtype=np.int32)[:, None]
    x = np.arange(width, dtype=np.int32)[None, :]
    checker = np.where((((x // 16) + (r // 16)) % 2) == 0, 24, 0)
    b = ((x * 255 // width + checker) & 0xFF).astype(np.uint8)
    g = ((r * 255 // height + (checker // 2)) & 0xFF).astype(np.uint8)
    r_ch = ((((x ^ r) & 0x7F) + 64) & 0xFF).astype(np.uint8)
    return np.ascontiguousarray(np.stack([b, g, r_ch], axis=-1))


def measure(
    bench_id: str,
    res_label: str,
    warmup: int,
    iters: int,
    fn: Callable[[], None],
) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    perf = time.perf_counter_ns
    for _ in range(iters):
        t0 = perf()
        fn()
        samples.append((perf() - t0) / 1000.0)
    samples.sort()
    median_us = statistics.median(samples)
    mean_us = sum(samples) / len(samples)
    min_us = samples[0]
    fps = 1_000_000.0 / median_us if median_us > 0.0 else 0.0
    return {
        "id": bench_id,
        "resolution": res_label,
        "median_us": round(median_us, 3),
        "mean_us": round(mean_us, 3),
        "min_us": round(min_us, 3),
        "fps": round(fps, 2),
    }


def measure_py_boundary_overhead(iters: int = 2000) -> float:
    """Estimate CPython -> cv2 C-API boundary overhead using a 1x1 BGR->Gray call."""
    tiny = np.zeros((1, 1, 3), dtype=np.uint8)
    dst = np.empty((1, 1), dtype=np.uint8)
    for _ in range(200):
        cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY, dst=dst)
    perf = time.perf_counter_ns
    samples = []
    for _ in range(iters):
        t0 = perf()
        cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY, dst=dst)
        samples.append((perf() - t0) / 1000.0)
    return round(statistics.median(samples), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Python OpenCV (cv2) + NumPy benchmark")
    parser.add_argument("--threads", default="auto", help="Thread count or 'auto'")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.iters < 1:
        parser.error("--iters must be >= 1")

    threads = os.cpu_count() or 1 if args.threads == "auto" else max(1, int(args.threads))
    cv2.setNumThreads(threads)
    active_threads = cv2.getNumThreads()

    boundary_us = measure_py_boundary_overhead()
    results = []

    for res_label, w, h in RESOLUTIONS:
        src_bgr = make_pattern_bgr(w, h)
        src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)

        # 1. cvtColor BGR -> Gray
        dst_gray = np.empty((h, w), dtype=np.uint8)
        results.append(
            measure(
                "cvt_bgr_to_gray",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY, dst=dst_gray),
            )
        )

        # 2. cvtColor BGR -> HSV
        dst_hsv = np.empty((h, w, 3), dtype=np.uint8)
        results.append(
            measure(
                "cvt_bgr_to_hsv",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.cvtColor(src_bgr, cv2.COLOR_BGR2HSV, dst=dst_hsv),
            )
        )

        # 3. resize Bilinear -> 640x640
        dst_640 = np.empty((640, 640, 3), dtype=np.uint8)
        results.append(
            measure(
                "resize_bilinear_640",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.resize(
                    src_bgr, (640, 640), dst=dst_640, interpolation=cv2.INTER_LINEAR
                ),
            )
        )

        # 4. warpAffine 25 deg Bilinear
        rot_m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 25.0, 1.0)
        dst_warp = np.empty((h, w, 3), dtype=np.uint8)
        results.append(
            measure(
                "warp_affine_25deg",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.warpAffine(
                    src_bgr,
                    rot_m,
                    (w, h),
                    dst=dst_warp,
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                ),
            )
        )

        # 5. GaussianBlur 5x5 BGR
        dst_blur = np.empty((h, w, 3), dtype=np.uint8)
        results.append(
            measure(
                "gaussian_blur_5x5",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.GaussianBlur(src_bgr, (5, 5), 0.0, dst=dst_blur),
            )
        )

        # 6. Sobel 3x3 L1 gradient magnitude (|Gx| + |Gy|)
        gx = np.empty((h, w), dtype=np.int16)
        gy = np.empty((h, w), dtype=np.int16)
        ax = np.empty((h, w), dtype=np.uint8)
        ay = np.empty((h, w), dtype=np.uint8)
        dst_sobel = np.empty((h, w), dtype=np.uint8)

        def run_sobel() -> None:
            cv2.Sobel(src_gray, cv2.CV_16S, 1, 0, dst=gx, ksize=3)
            cv2.Sobel(src_gray, cv2.CV_16S, 0, 1, dst=gy, ksize=3)
            cv2.convertScaleAbs(gx, dst=ax)
            cv2.convertScaleAbs(gy, dst=ay)
            cv2.add(ax, ay, dst=dst_sobel)

        results.append(measure("sobel_3x3_mag", res_label, args.warmup, args.iters, run_sobel))

        # 7. pyrDown BGR
        dst_pyr = np.empty(((h + 1) // 2, (w + 1) // 2, 3), dtype=np.uint8)
        results.append(
            measure(
                "pyr_down_bgr",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.pyrDown(src_bgr, dst=dst_pyr),
            )
        )

        # 8. equalizeHist Gray
        dst_eq = np.empty((h, w), dtype=np.uint8)
        results.append(
            measure(
                "equalize_hist_gray",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.equalizeHist(src_gray, dst=dst_eq),
            )
        )

        # 9. Idiomatic Python YOLOv8 F32 pipeline:
        #    Letterbox(640x640, 114) + BGR->RGB + /255.0 + HWC->CHW contiguous tensor
        scale = min(640.0 / w, 640.0 / h)
        rw = max(1, int(round(w * scale)))
        rh = max(1, int(round(h * scale)))
        pad_x = (640 - rw) // 2
        pad_y = (640 - rh) // 2
        pad_r = 640 - rw - pad_x
        pad_b = 640 - rh - pad_y
        resized_buf = np.empty((rh, rw, 3), dtype=np.uint8)
        lb_buf = np.empty((640, 640, 3), dtype=np.uint8)
        rgb_buf = np.empty((640, 640, 3), dtype=np.uint8)
        chw_f32 = np.empty((3, 640, 640), dtype=np.float32)
        chw_f16 = np.empty((3, 640, 640), dtype=np.float16)
        inv_255 = np.float32(1.0 / 255.0)

        def run_yolov8_f32() -> None:
            if rw == w and rh == h:
                cv2.copyMakeBorder(
                    src_bgr, pad_y, pad_b, pad_x, pad_r, cv2.BORDER_CONSTANT, dst=lb_buf, value=(114, 114, 114)
                )
            else:
                cv2.resize(src_bgr, (rw, rh), dst=resized_buf, interpolation=cv2.INTER_LINEAR)
                cv2.copyMakeBorder(
                    resized_buf, pad_y, pad_b, pad_x, pad_r, cv2.BORDER_CONSTANT, dst=lb_buf, value=(114, 114, 114)
                )
            cv2.cvtColor(lb_buf, cv2.COLOR_BGR2RGB, dst=rgb_buf)
            np.multiply(rgb_buf.transpose(2, 0, 1), inv_255, out=chw_f32)

        results.append(
            measure("yolov8_preprocess_f32", res_label, args.warmup, args.iters, run_yolov8_f32)
        )

        # 10. Idiomatic Python YOLOv8 F16 pipeline (pre-allocated CHW F16 destination)
        def run_yolov8_f16() -> None:
            if rw == w and rh == h:
                cv2.copyMakeBorder(
                    src_bgr, pad_y, pad_b, pad_x, pad_r, cv2.BORDER_CONSTANT, dst=lb_buf, value=(114, 114, 114)
                )
            else:
                cv2.resize(src_bgr, (rw, rh), dst=resized_buf, interpolation=cv2.INTER_LINEAR)
                cv2.copyMakeBorder(
                    resized_buf, pad_y, pad_b, pad_x, pad_r, cv2.BORDER_CONSTANT, dst=lb_buf, value=(114, 114, 114)
                )
            cv2.cvtColor(lb_buf, cv2.COLOR_BGR2RGB, dst=rgb_buf)
            np.multiply(rgb_buf.transpose(2, 0, 1), inv_255, out=chw_f32)
            np.copyto(chw_f16, chw_f32)

        results.append(
            measure("yolov8_preprocess_f16", res_label, args.warmup, args.iters, run_yolov8_f16)
        )

        # 11. OpenCV `cv2.dnn.blobFromImage` (note: Python cv2 lacks a `dst` arg and allocates per call)
        results.append(
            measure(
                "dnn_blob_resize_f32",
                res_label,
                args.warmup,
                args.iters,
                lambda: cv2.dnn.blobFromImage(
                    src_bgr, 1.0 / 255.0, (640, 640), swapRB=True, crop=False, ddepth=cv2.CV_32F
                ),
            )
        )

    payload = {
        "engine": "opencv-python",
        "track": "python-cv2",
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "python_boundary_overhead_us": boundary_us,
        "threads": active_threads,
        "warmup": args.warmup,
        "iters": args.iters,
        "benchmarks": results,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
