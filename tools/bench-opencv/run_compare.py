#!/usr/bin/env python3
"""Dual-track OpenCV vs. RustCV benchmark orchestrator and Markdown report generator.

Track 1 (Native Engine-vs-Engine):
  Native C++ OpenCV 4 (`cpp/bench_opencv.cpp`, -O3, zero Python overhead) vs. Native RustCV.
Track 2 (Production Python AI/CV Workflow):
  Python `cv2 + NumPy` (`python/bench_cv2.py` via `uv` or local Python) vs. Native RustCV.

Usage:
  python3 tools/bench-opencv/run_compare.py [--iters 100] [--warmup 15] [--tracks all|cpp|python]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNER_MANIFEST = ROOT / "rustcv-runner" / "Cargo.toml"
CPP_SRC = ROOT / "cpp" / "bench_opencv.cpp"
BUILD_DIR = ROOT / "build"
PY_SCRIPT = ROOT / "python" / "bench_cv2.py"
RESULTS_DIR = ROOT / "results"

BENCH_LABELS = {
    "cvt_bgr_to_gray": "`cvt_color` (`BGR → Gray`)",
    "cvt_bgr_to_hsv": "`cvt_color` (`BGR → HSV`)",
    "resize_bilinear_640": "`resize` (`Bilinear → 640×640`)",
    "warp_affine_25deg": "`warp_affine` (`25° Bilinear`)",
    "gaussian_blur_5x5": "`gaussian_blur` (`5×5 BGR`)",
    "sobel_3x3_mag": "`sobel` (`3×3 L1 Gx+Gy Gray`)",
    "pyr_down_bgr": "`pyr_down` (`5×5 BGR`)",
    "equalize_hist_gray": "`equalize_hist` (`Gray`)",
    "yolov8_preprocess_f32": "**AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`)",
    "yolov8_preprocess_f16": "**AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`)",
    "dnn_blob_resize_f32": "**`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`)",
}


def run_json(cmd: list[str], cwd: Path | None = None) -> dict:
    print(f"[RUN] {' '.join(cmd)}", file=sys.stderr)
    out = subprocess.check_output(cmd, cwd=cwd, text=True)
    return json.loads(out)


def build_rustcv_runner() -> Path:
    cmd = ["cargo", "build", "--release", "--manifest-path", str(RUNNER_MANIFEST)]
    print(f"[BUILD] {' '.join(cmd)}", file=sys.stderr)
    subprocess.check_call(cmd)
    exe = "rustcv-bench-runner.exe" if os.name == "nt" else "rustcv-bench-runner"
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if os.environ.get("CARGO_TARGET_DIR") else (ROOT / "rustcv-runner" / "target")
    return target_dir / "release" / exe


def try_build_cpp_opencv() -> Path | None:
    if not shutil.which("pkg-config"):
        print("[SKIP Track 1] pkg-config not found in PATH.", file=sys.stderr)
        return None
    pkg = None
    for pkg_name in ("opencv4", "opencv5"):
        cand = subprocess.run(
            ["pkg-config", "--cflags", "--libs", pkg_name],
            capture_output=True,
            text=True,
        )
        if cand.returncode == 0:
            pkg = cand
            break
    if pkg is None:
        print(
            "[SKIP Track 1] OpenCV C++ headers not found (`pkg-config opencv4/opencv5` failed).\n"
            "  Install manually:\n"
            "    macOS : brew install opencv pkg-config\n"
            "    Ubuntu: sudo apt-get install -y libopencv-dev pkg-config",
            file=sys.stderr,
        )
        return None

    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        print("[SKIP Track 1] No C++ compiler (clang++/g++/c++) found in PATH.", file=sys.stderr)
        return None

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_bin = BUILD_DIR / ("bench_opencv.exe" if os.name == "nt" else "bench_opencv")
    raw_flags = shlex.split(pkg.stdout.strip(), posix=(os.name != "nt"))
    flags = [tok.strip('"') if os.name == "nt" else tok for tok in raw_flags]
    cmd = [cxx, "-O3", "-std=c++17", str(CPP_SRC), "-o", str(out_bin), *flags]
    print(f"[BUILD] {' '.join(cmd)}", file=sys.stderr)
    subprocess.check_call(cmd)
    return out_bin


def build_python_cv2_cmd(threads: str, warmup: int, iters: int) -> list[str] | None:
    # Prefer `uv run` for zero-pollution isolated opencv-python-headless + numpy execution.
    # Use `python` (not `python3`) so the command works identically on Windows, macOS, and Linux.
    if shutil.which("uv"):
        return [
            "uv",
            "run",
            "--no-project",
            "--with",
            "opencv-python-headless",
            "--with",
            "numpy",
            "python",
            str(PY_SCRIPT),
            "--threads",
            threads,
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]
    # Fallback to current Python if cv2 & numpy are already installed.
    check = subprocess.run(
        [sys.executable, "-c", "import cv2, numpy"],
        capture_output=True,
    )
    if check.returncode == 0:
        return [
            sys.executable,
            str(PY_SCRIPT),
            "--threads",
            threads,
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]
    print(
        "[SKIP Track 2] Neither `uv` nor local `cv2`/`numpy` found.\n"
        "  Install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`) or `pip install opencv-python-headless numpy`.",
        file=sys.stderr,
    )
    return None


def fmt_us(us: float) -> str:
    return f"{us / 1000.0:.2f} ms" if us >= 1000.0 else f"{us:.1f} µs"


def fmt_ratio(opencv_us: float, rustcv_us: float) -> str:
    if rustcv_us <= 0.0 or opencv_us <= 0.0:
        return "N/A"
    ratio = opencv_us / rustcv_us
    if ratio >= 1.05:
        return f"**{ratio:.2f}× faster**"
    if ratio <= 0.95:
        return f"{ratio:.2f}× ({1.0 / ratio:.2f}× slower)"
    return f"{ratio:.2f}× (parity)"


def index_by_key(data: dict) -> dict[tuple[str, str], dict]:
    return {(b["id"], b["resolution"]): b for b in data["benchmarks"]}


def render_table(
    title: str,
    note: str,
    rc_1t: dict,
    rc_mt: dict,
    ocv_1t: dict,
    ocv_mt: dict,
    ocv_label: str,
) -> str:
    m_rc1 = index_by_key(rc_1t)
    m_rcm = index_by_key(rc_mt)
    m_oc1 = index_by_key(ocv_1t)
    m_ocm = index_by_key(ocv_mt)

    lines = [
        f"## {title}",
        "",
        note,
        "",
        f"| Benchmark | Res | RustCV (1T) | {ocv_label} (1T) | 1T Ratio | RustCV ({rc_mt['threads']}T) | {ocv_label} ({ocv_mt['threads']}T) | MT Ratio |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b in rc_1t["benchmarks"]:
        key = (b["id"], b["resolution"])
        if key not in m_oc1 or key not in m_ocm:
            continue
        r1 = m_rc1[key]["median_us"]
        rm = m_rcm[key]["median_us"]
        o1 = m_oc1[key]["median_us"]
        om = m_ocm[key]["median_us"]
        label = BENCH_LABELS.get(b["id"], f"`{b['id']}`")
        lines.append(
            f"| {label} | `{b['resolution']}` | {fmt_us(r1)} | {fmt_us(o1)} | {fmt_ratio(o1, r1)} | {fmt_us(rm)} | {fmt_us(om)} | {fmt_ratio(om, rm)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dual-Track RustCV vs. OpenCV Benchmarks")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--tracks", choices=["all", "cpp", "python"], default="all")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.iters < 1:
        parser.error("--iters must be >= 1")

    rc_bin = build_rustcv_runner()
    rc_1t = run_json([str(rc_bin), "--threads", "1", "--warmup", str(args.warmup), "--iters", str(args.iters)])
    rc_mt = run_json([str(rc_bin), "--threads", "auto", "--warmup", str(args.warmup), "--iters", str(args.iters)])

    report_payload: dict = {
        "platform": f"{platform.system().lower()}-{platform.machine().lower()}",
        "os": platform.platform(),
        "logical_cpus": os.cpu_count() or 1,
        "rustcv_1t": rc_1t,
        "rustcv_mt": rc_mt,
    }

    md_sections = [
        f"# RustCV vs. OpenCV Dual-Track Benchmark — `{report_payload['platform']}`",
        "",
        f"- **OS**: `{report_payload['os']}`",
        f"- **Logical CPUs**: `{report_payload['logical_cpus']}`",
        f"- **RustCV SIMD Backend**: `{rc_1t['simd_backend']}` (`--features parallel`, steady-state 0 heap allocs)",
        f"- **Measurement**: Median latency over `{args.iters}` timed iterations after `{args.warmup}` warmup passes on identical deterministic BGR/Gray frames.",
        "",
    ]

    if args.tracks in ("all", "cpp"):
        cpp_bin = try_build_cpp_opencv()
        if cpp_bin is not None:
            ocv_cpp_1t = run_json([str(cpp_bin), "--threads", "1", "--warmup", str(args.warmup), "--iters", str(args.iters)])
            ocv_cpp_mt = run_json([str(cpp_bin), "--threads", "auto", "--warmup", str(args.warmup), "--iters", str(args.iters)])
            report_payload["opencv_cpp_1t"] = ocv_cpp_1t
            report_payload["opencv_cpp_mt"] = ocv_cpp_mt
            md_sections.append(
                render_table(
                    f"Track 1 — Native C++ OpenCV `{ocv_cpp_1t['opencv_version']}` vs. Native RustCV (Zero Python Overhead)",
                    "> Apples-to-apples native engine benchmark (`clang++`/`g++ -O3` vs. `rustc --release`, pre-allocated `Mat` buffers, identical `setNumThreads`). Ratio `> 1.0×` means RustCV is faster.",
                    rc_1t,
                    rc_mt,
                    ocv_cpp_1t,
                    ocv_cpp_mt,
                    "OpenCV C++",
                )
            )

    if args.tracks in ("all", "python"):
        py_cmd_1t = build_python_cv2_cmd("1", args.warmup, args.iters)
        py_cmd_mt = build_python_cv2_cmd("auto", args.warmup, args.iters)
        if py_cmd_1t is not None and py_cmd_mt is not None:
            ocv_py_1t = run_json(py_cmd_1t)
            ocv_py_mt = run_json(py_cmd_mt)
            report_payload["opencv_py_1t"] = ocv_py_1t
            report_payload["opencv_py_mt"] = ocv_py_mt
            md_sections.append(
                render_table(
                    f"Track 2 — Python `cv2` `{ocv_py_1t['opencv_version']}` + NumPy `{ocv_py_1t['numpy_version']}` vs. Native RustCV",
                    f"> Real-world Python AI/CV workflow benchmark (pre-allocated `dst` buffers for all operators except `cv2.dnn.blobFromImage`, whose Python binding lacks a `dst` argument). Measured CPython→`cv2` C-API call-boundary overhead: **~{ocv_py_1t['python_boundary_overhead_us']} µs/call** (material for `< 20 µs` micro-kernels; `< 1%` for `> 200 µs` kernels and AI preprocessing pipelines). Ratio `> 1.0×` means RustCV is faster.",
                    rc_1t,
                    rc_mt,
                    ocv_py_1t,
                    ocv_py_mt,
                    "Python cv2",
                )
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = report_payload["platform"]
    md_text = "\n".join(md_sections)
    md_path = RESULTS_DIR / f"{slug}.md"
    json_path = RESULTS_DIR / f"{slug}.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    print(md_text)
    print(f"\nSaved Markdown report: {md_path}", file=sys.stderr)
    print(f"Saved JSON telemetry : {json_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
