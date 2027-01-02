// Track 1: Native C++ OpenCV steady-state benchmark (zero Python boundary overhead).
//
// Compiles cleanly against OpenCV 4.x (`pkg-config --cflags --libs opencv4`):
//   c++ -O3 -std=c++17 bench_opencv.cpp $(pkg-config --cflags --libs opencv4) -o bench_opencv
//
// Generates the exact bit-for-bit deterministic BGR/Gray test images as `rustcv-runner`,
// pins `cv::setNumThreads(N)`, pre-allocates all destination buffers, and outputs identical JSON.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#if __has_include(<opencv2/dnn.hpp>)
#include <opencv2/dnn.hpp>
#define HAS_OPENCV_DNN 1
#else
#define HAS_OPENCV_DNN 0
#endif

namespace {

volatile std::uint64_t g_sink = 0;

inline void do_not_optimize(const cv::Mat& m) {
    if (!m.empty() && m.data != nullptr) {
        g_sink ^= static_cast<std::uint64_t>(m.data[0]);
    }
}

cv::Mat make_pattern_bgr(int width, int height) {
    cv::Mat mat(height, width, CV_8UC3);
    for (int r = 0; r < height; ++r) {
        auto* row = mat.ptr<std::uint8_t>(r);
        for (int x = 0; x < width; ++x) {
            const int checker = (((x / 16) + (r / 16)) % 2 == 0) ? 24 : 0;
            const std::uint8_t b = static_cast<std::uint8_t>((x * 255 / width + checker) & 0xFF);
            const std::uint8_t g =
                static_cast<std::uint8_t>((r * 255 / height + (checker / 2)) & 0xFF);
            const std::uint8_t r_ch = static_cast<std::uint8_t>((((x ^ r) & 0x7F) + 64) & 0xFF);
            row[x * 3 + 0] = b;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = r_ch;
        }
    }
    return mat;
}

struct BenchEntry {
    std::string id;
    std::string resolution;
    double median_us;
    double mean_us;
    double min_us;
    double fps;
};

template <typename Fn>
BenchEntry measure(const std::string& id, const std::string& res, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double us =
            std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(t1 - t0).count();
        samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    const double median = (samples.size() % 2 == 1)
                              ? samples[samples.size() / 2]
                              : 0.5 * (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]);
    const double mean =
        std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    const double min_v = samples.front();
    const double fps = (median > 0.0) ? (1e6 / median) : 0.0;
    return BenchEntry{id, res, median, mean, min_v, fps};
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(ch); break;
        }
    }
    return out;
}

// Brief deterministic CPU clock ramp-up (~15 ms) matching `rustcv-runner` so OS schedulers
// promote the freshly spawned process onto performance cores before timing benchmark #1.
void warmup_cpu_clock() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15);
    std::uint64_t acc = 0x9E3779B97F4A7C15ULL;
    while (std::chrono::steady_clock::now() < deadline) {
        for (int i = 0; i < 4096; ++i) {
            acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        }
        g_sink ^= acc;
    }
}

}  // namespace

int main(int argc, char** argv) {
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 1;
    int warmup = 15;
    int iters = 100;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val != "auto") {
                threads = std::max(1, std::stoi(val));
            }
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::max(1, std::stoi(argv[++i]));
        }
    }

    cv::setNumThreads(threads);
    const int active_threads = cv::getNumThreads();

    warmup_cpu_clock();

    const std::pair<std::string, cv::Size> resolutions[2] = {
        {"640x480", cv::Size(640, 480)},
        {"1280x720", cv::Size(1280, 720)},
    };

    std::vector<BenchEntry> results;

    for (const auto& entry : resolutions) {
        const std::string& res_label = entry.first;
        const cv::Size sz = entry.second;
        const int w = sz.width;
        const int h = sz.height;
        cv::Mat src_bgr = make_pattern_bgr(w, h);
        cv::Mat src_gray;
        cv::cvtColor(src_bgr, src_gray, cv::COLOR_BGR2GRAY);

        // 1. cvtColor BGR -> Gray
        {
            cv::Mat dst(h, w, CV_8UC1);
            results.push_back(measure("cvt_bgr_to_gray", res_label, warmup, iters, [&]() {
                cv::cvtColor(src_bgr, dst, cv::COLOR_BGR2GRAY);
                do_not_optimize(dst);
            }));
        }

        // 2. cvtColor BGR -> HSV
        {
            cv::Mat dst(h, w, CV_8UC3);
            results.push_back(measure("cvt_bgr_to_hsv", res_label, warmup, iters, [&]() {
                cv::cvtColor(src_bgr, dst, cv::COLOR_BGR2HSV);
                do_not_optimize(dst);
            }));
        }

        // 3. resize Bilinear -> 640x640
        {
            cv::Mat dst(640, 640, CV_8UC3);
            results.push_back(measure("resize_bilinear_640", res_label, warmup, iters, [&]() {
                cv::resize(src_bgr, dst, cv::Size(640, 640), 0.0, 0.0, cv::INTER_LINEAR);
                do_not_optimize(dst);
            }));
        }

        // 4. warpAffine 25 deg Bilinear, BORDER_CONSTANT(0)
        // Compute the standard OpenCV 2x3 rotation matrix directly (identical to
        // `cv::getRotationMatrix2D`, portable across OpenCV 4.x `<imgproc.hpp>` and
        // OpenCV 5.x `<geometry.hpp>`).
        {
            const double cx = w * 0.5;
            const double cy = h * 0.5;
            const double rad = 25.0 * (3.14159265358979323846 / 180.0);
            const double alpha = std::cos(rad);
            const double beta = std::sin(rad);
            cv::Mat m(2, 3, CV_64FC1);
            m.at<double>(0, 0) = alpha;
            m.at<double>(0, 1) = beta;
            m.at<double>(0, 2) = (1.0 - alpha) * cx - beta * cy;
            m.at<double>(1, 0) = -beta;
            m.at<double>(1, 1) = alpha;
            m.at<double>(1, 2) = beta * cx + (1.0 - alpha) * cy;
            cv::Mat dst(h, w, CV_8UC3);
            results.push_back(measure("warp_affine_25deg", res_label, warmup, iters, [&]() {
                cv::warpAffine(src_bgr, dst, m, sz, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                               cv::Scalar(0, 0, 0));
                do_not_optimize(dst);
            }));
        }

        // 5. GaussianBlur 5x5 BGR
        {
            cv::Mat dst(h, w, CV_8UC3);
            results.push_back(measure("gaussian_blur_5x5", res_label, warmup, iters, [&]() {
                cv::GaussianBlur(src_bgr, dst, cv::Size(5, 5), 0.0);
                do_not_optimize(dst);
            }));
        }

        // 6. Sobel 3x3 L1 gradient magnitude (|Gx| + |Gy|) matching RustCV `sobel_into`
        {
            cv::Mat gx(h, w, CV_16SC1), gy(h, w, CV_16SC1);
            cv::Mat ax(h, w, CV_8UC1), ay(h, w, CV_8UC1), dst(h, w, CV_8UC1);
            results.push_back(measure("sobel_3x3_mag", res_label, warmup, iters, [&]() {
                cv::Sobel(src_gray, gx, CV_16S, 1, 0, 3);
                cv::Sobel(src_gray, gy, CV_16S, 0, 1, 3);
                cv::convertScaleAbs(gx, ax);
                cv::convertScaleAbs(gy, ay);
                cv::add(ax, ay, dst);
                do_not_optimize(dst);
            }));
        }

        // 7. pyrDown BGR
        {
            cv::Mat dst((h + 1) / 2, (w + 1) / 2, CV_8UC3);
            results.push_back(measure("pyr_down_bgr", res_label, warmup, iters, [&]() {
                cv::pyrDown(src_bgr, dst);
                do_not_optimize(dst);
            }));
        }

        // 8. equalizeHist Gray
        {
            cv::Mat dst(h, w, CV_8UC1);
            results.push_back(measure("equalize_hist_gray", res_label, warmup, iters, [&]() {
                cv::equalizeHist(src_gray, dst);
                do_not_optimize(dst);
            }));
        }

        // 9. Idiomatic OpenCV C++ YOLOv8 F32 pipeline:
        //    Letterbox(640x640, 114) + BGR->RGB + /255.0 + HWC->CHW (pre-allocated planes)
        {
            const double scale = std::min(640.0 / w, 640.0 / h);
            const int rw = std::max(1, static_cast<int>(std::round(w * scale)));
            const int rh = std::max(1, static_cast<int>(std::round(h * scale)));
            const int pad_x = (640 - rw) / 2;
            const int pad_y = (640 - rh) / 2;
            const int pad_r = 640 - rw - pad_x;
            const int pad_b = 640 - rh - pad_y;

            cv::Mat resized(rh, rw, CV_8UC3);
            cv::Mat letterboxed(640, 640, CV_8UC3);
            cv::Mat rgb(640, 640, CV_8UC3);
            cv::Mat f32_hwc(640, 640, CV_32FC3);
            std::vector<float> chw_buf(3 * 640 * 640);
            cv::Mat planes[3] = {
                cv::Mat(640, 640, CV_32FC1, chw_buf.data()),
                cv::Mat(640, 640, CV_32FC1, chw_buf.data() + 640 * 640),
                cv::Mat(640, 640, CV_32FC1, chw_buf.data() + 2 * 640 * 640),
            };

            results.push_back(measure("yolov8_preprocess_f32", res_label, warmup, iters, [&]() {
                if (rw == w && rh == h) {
                    cv::copyMakeBorder(src_bgr, letterboxed, pad_y, pad_b, pad_x, pad_r,
                                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
                } else {
                    cv::resize(src_bgr, resized, cv::Size(rw, rh), 0.0, 0.0, cv::INTER_LINEAR);
                    cv::copyMakeBorder(resized, letterboxed, pad_y, pad_b, pad_x, pad_r,
                                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
                }
                cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
                rgb.convertTo(f32_hwc, CV_32FC3, 1.0 / 255.0);
                cv::split(f32_hwc, planes);
                do_not_optimize(planes[0]);
            }));
        }

        // 10. Idiomatic OpenCV C++ YOLOv8 F16 pipeline (CV_16F CHW planes)
        // Note: OpenCV 4.x `splitTab[CV_16F]` is null (`CV_Assert(func != 0)`), so we convert
        // `f32_hwc -> CV_16FC3` into `f16_hwc_buf` and deinterleave the raw 16-bit elements
        // via `CV_16UC3 -> CV_16UC1` `cv::split` (bit-identical FP16 copy via `hal::split16u`).
        {
            const double scale = std::min(640.0 / w, 640.0 / h);
            const int rw = std::max(1, static_cast<int>(std::round(w * scale)));
            const int rh = std::max(1, static_cast<int>(std::round(h * scale)));
            const int pad_x = (640 - rw) / 2;
            const int pad_y = (640 - rh) / 2;
            const int pad_r = 640 - rw - pad_x;
            const int pad_b = 640 - rh - pad_y;

            cv::Mat resized(rh, rw, CV_8UC3);
            cv::Mat letterboxed(640, 640, CV_8UC3);
            cv::Mat rgb(640, 640, CV_8UC3);
            cv::Mat f32_hwc(640, 640, CV_32FC3);
            std::vector<std::uint16_t> f16_hwc_buf(3 * 640 * 640);
            cv::Mat f16_hwc(640, 640, CV_16FC3, f16_hwc_buf.data());
            cv::Mat f16_hwc_u16(640, 640, CV_16UC3, f16_hwc_buf.data());
            std::vector<std::uint16_t> chw_buf(3 * 640 * 640);
            cv::Mat planes[3] = {
                cv::Mat(640, 640, CV_16UC1, chw_buf.data()),
                cv::Mat(640, 640, CV_16UC1, chw_buf.data() + 640 * 640),
                cv::Mat(640, 640, CV_16UC1, chw_buf.data() + 2 * 640 * 640),
            };

            results.push_back(measure("yolov8_preprocess_f16", res_label, warmup, iters, [&]() {
                if (rw == w && rh == h) {
                    cv::copyMakeBorder(src_bgr, letterboxed, pad_y, pad_b, pad_x, pad_r,
                                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
                } else {
                    cv::resize(src_bgr, resized, cv::Size(rw, rh), 0.0, 0.0, cv::INTER_LINEAR);
                    cv::copyMakeBorder(resized, letterboxed, pad_y, pad_b, pad_x, pad_r,
                                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
                }
                cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
                rgb.convertTo(f32_hwc, CV_32FC3, 1.0 / 255.0);
                f32_hwc.convertTo(f16_hwc, CV_16FC3);
                cv::split(f16_hwc_u16, planes);
                do_not_optimize(planes[0]);
            }));
        }

        // 11. OpenCV native `cv::dnn::blobFromImage` (stretch resize 640x640, swapRB, /255, CHW F32)
#if HAS_OPENCV_DNN
        {
            cv::Mat blob;
            results.push_back(measure("dnn_blob_resize_f32", res_label, warmup, iters, [&]() {
                cv::dnn::blobFromImage(src_bgr, blob, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(),
                                       true, false, CV_32F);
                do_not_optimize(blob);
            }));
        }
#endif
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "{\n";
    std::cout << "  \"engine\": \"opencv-cpp\",\n";
    std::cout << "  \"track\": \"native-cpp\",\n";
    std::cout << "  \"opencv_version\": \"" << json_escape(CV_VERSION) << "\",\n";
    std::cout << "  \"threads\": " << active_threads << ",\n";
    std::cout << "  \"warmup\": " << warmup << ",\n";
    std::cout << "  \"iters\": " << iters << ",\n";
    std::cout << "  \"benchmarks\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << "    {\"id\": \"" << r.id << "\", \"resolution\": \"" << r.resolution
                  << "\", \"median_us\": " << r.median_us << ", \"mean_us\": " << r.mean_us
                  << ", \"min_us\": " << r.min_us << ", \"fps\": " << std::setprecision(2) << r.fps
                  << std::setprecision(3) << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
