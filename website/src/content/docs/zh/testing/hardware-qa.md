---
title: 硬件兼容与真机测试报告
description: RustCV 在 Linux (V4L2)、macOS Apple Silicon 与 Intel (AVFoundation)、Windows (MSMF) 四大桌面平台/架构的实机验收报告与硬件兼容清单（HCL）。
---

RustCV `v0.5.0` 已通过全引导跨平台 QA 测试引擎（`tools/qa`）与 `rustcv-doctor`，在 **4 套桌面真机平台/指令集环境** —— **Linux `x86_64`（V4L2 + AVX2）**、**macOS `aarch64` Apple M4（AVFoundation + NEON）**、**macOS `x86_64`（AVFoundation + AVX2）** 与 **Windows `x86_64`（MediaFoundation / MSMF + AVX2）** 完成全面实机验证。

四平台在 30+ 项 SIMD/多核并行/稳态零分配基线、0 丢帧稳态压测、动态分辨率热切换、多摄像头 `open_by_id` 切换（含 IR 红外与 Depth 深度节点精准识别跳过）以及破坏性 USB 热拔线 + 重插自动恢复测试中全部达成 **100% PASS（0 失败）**。

---

## `v0.5.0` 四平台验收总览

| 平台 | 测试系统与处理器 | 采集后端与 SIMD | 验收结论 | 通过 / 失败 / 跳过 | 完整原始报告 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`linux-x86_64`** | Ubuntu 22.04.5 LTS（内核 6.8，Intel Ultra 9 275HX，24 线程） | Linux V4L2 + `avx2` | **PASS** | 30 / 0 / 2 | [`linux-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/linux-x86_64.md) |
| **`macos-aarch64`** | macOS 26.5.2（Darwin 25.5，Apple M4，10 线程） | macOS AVFoundation + `neon` | **PASS** | 28 / 0 / 2 | [`macos-aarch64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/macos-aarch64.md) |
| **`macos-x86_64`** | macOS 13.7.8（Darwin 22.6，Intel Core i7，8 线程） | macOS AVFoundation + `avx2` | **PASS** | 30 / 0 / 1 | [`macos-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/macos-x86_64.md) |
| **`windows-x86_64`** | Windows 11（Build 26300.10251，24 线程） | Windows MediaFoundation + `avx2` | **PASS** | 30 / 0 / 1 | [`windows-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/windows-x86_64.md) |

> GitHub 完整汇总矩阵：[`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md) · 历史版本归档：[`v0.4.0`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)

---

## 核心硬件量化实测数据（`v0.5.0`）

| 平台 | 主摄 720p `--max-fps` 并行 5 秒压测 | 分辨率热切换（`480p↔720p`） | USB 热拔线检测（`Orbbec Gemini 335`） | USB 重插自动恢复 |
| :--- | :--- | :--- | :---: | :--- |
| **Linux `x86_64`（V4L2）** | `1280x720` MJPG · **28.76 fps** · **0 丢帧** · p99 `36.42ms` | 内置 10/10 OK · Orbbec 11/11 OK | **47 ms**（`V4L2 device hung up`） | 自动重连恢复 73 帧（**24.5 fps**） |
| **macOS `aarch64`（AVF + NEON）** | `1280x720` @ 60fps BGRA32 · **54.95 fps** · p95 `19.81ms` | Orbbec 10/10 OK（**~60.0 fps**，2,462 帧） | **3002 ms**（超时安全退出，零崩溃死锁） | 自动重连恢复 343 帧（**28.5 fps**） |
| **macOS `x86_64`（AVF + AVX2）** | `1280x720` BGRA32 · **26.07 fps** · **0 丢帧** · p95 `43.52ms` | FaceTime 11/11 OK · Orbbec 11/11 OK（**~60.4 fps**，2,938 帧） | **3002 ms**（超时安全退出，零崩溃死锁） | 自动重连恢复 269 帧（**24.3 fps**） |
| **Windows `x86_64`（MSMF）** | `1280x720` NV12 · **28.72 fps** · **0 丢帧** · p99 `49.78ms` | 内置 5/5 OK · Orbbec 10/10 OK（**~60.6 fps**，1,497 帧） | **30 ms**（`MSMF disconnect`） | 自动重连恢复 219 帧（**27.9 fps**） |

---

## 四平台检查项横向对比矩阵（`v0.5.0`）

| 检查项 | Linux `x86_64` | macOS `aarch64` | macOS `x86_64` | Windows `x86_64` |
| :--- | :---: | :---: | :---: | :---: |
| 全 Workspace 单元测试、Golden Reference、SIMD 与稳态 0 堆分配门禁 | `PASS` | `PASS` | `PASS` | `PASS` |
| SIMD 比特级一致性门禁（`rustcv::simd` 与 `rustcv_camera::simd`） | `PASS` | `PASS` | `PASS` | `PASS` |
| 多核并行比特级一致性与 0 分配门禁（`parallel,ndarray`） | `PASS` | `PASS` | `PASS` | `PASS` |
| Feature 裁剪矩阵（`--no-default-features`、无头 `camera`、`ttf-font`、`tracing`） | `PASS` | `PASS` | `PASS` | `PASS` |
| 可选 SIMD `turbojpeg` 编解码测试 | `SKIP` | `SKIP` | `PASS` | `PASS` |
| `v0.5.0` 与 `v0.4.0` 无硬件示例冒烟（`pyramid_hist` / `simd_parallel` / `dlpack_blob` / `custom_backend` / `cancel_timeout_rollback` / `colorimetry_and_limits` / `simulation`） | `PASS` | `PASS` | `PASS` | `PASS` |
| Rustdoc 严格门禁（`-D warnings`）与官网 WASM（`+simd128`）`< 60 KiB` 体积门禁 | `PASS` | `PASS` | `PASS` | `PASS` |
| 供应链与许可证审计（`cargo deny`） | `SKIP` | `PASS` | `SKIP` | `SKIP` |
| Linux 真实内核 `vivid` V4L2 驱动集成测试 | `PASS` | — | — | — |
| `Camera::list_devices()` 与 `rustcv-doctor`（`--no-capture`、3 秒、720p 并行 5 秒压测） | `PASS` | `PASS` | `PASS` | `PASS` |
| 同步硬件控制 `CameraControls` 探测 | `PASS` | `PASS` | `PASS` | `PASS` |
| 实时画面预览与动态分辨率热切换（内置 + Orbbec Gemini 335） | `PASS` | `PASS` | `PASS` | `PASS` |
| 破坏性 USB 热拔线检测与重插自动恢复显示 | `PASS` | `PASS` | `PASS` | `PASS` |
| 多摄像头 `open_by_id` 顺序切换（含 IR 红外 / Depth 深度节点自动识别跳过） | `PASS` | `SKIP` | `PASS` | `PASS` |
| 系统相机隐私权限预检 | `PASS` | `PASS` | `PASS` | `PASS` |

---

## 已验证硬件兼容清单（HCL）

| 设备型号 | 系统与后端 | 验证模式 | 实测帧率与丢帧 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **Orbbec Gemini 335**（3D RGB-D 多节点 UVC） | Linux（V4L2）、macOS M4 与 Intel（AVFoundation）、Windows 11（MSMF） | `640x480`、`1280x720`（MJPG / YUYV / NV12 / BGRA32，`max_fps`） | 60.0–60.6 FPS，0% 丢帧 | 四端 42/42 次热切换全过，USB 热拔线（Linux/Win 30–47ms）与自动重连恢复，IR/Depth 节点精准跳过 |
| **DJI Osmo Pocket 4**（USB UVC） | Linux（V4L2）、macOS（AVFoundation）、Windows 11（MSMF） | `1920x1080`、`1080x1920`（MJPG / NV12 / BGRA32） | 29.6–30.7 FPS，0% 丢帧 | 热切分辨率 + USB 热拔线（Linux/Win 6–12ms）与自动重连恢复 |
| **USB2.0 FHD UVC WebCam**（内置 RGB + IR） | Linux（V4L2）、Windows 11（MSMF） | `640x480` YUYV/NV12、`1280x720` MJPG/NV12 | 28.0–31.3 FPS，0% 丢帧 | `CameraControls`、480p↔720p 热切、自动跳过 IR（`GREY`）节点 |
| **Apple FaceTime HD Camera**（内置） | macOS（AVFoundation） | `640x480`、`1280x720`（`BGRA32`） | 26.1–30.1 FPS，0% 丢帧 | 原生 `activeFormat` + `vImage` 缩放，热切通过 |
| **OBS Virtual Camera** | macOS（AVFoundation） | 原生虚拟流（`BGRA32`） | 20/20 帧正常 | 多摄像头 `open_by_id` 切换验证通过 |
| **Chicony USB2.0 HD / WED Camera** | Linux（Debian 13 V4L2） | `640x480` YUYV、`1280x720` / `1920x1080` MJPEG | 30.0 FPS，0% 丢帧 | 社区 Issue #11 / PR #12 实机验证 |
| **Linux `vivid` 虚拟内核驱动** | Linux（Ubuntu 22.04 + CI，V4L2） | `640x480` → `320x240`（YUYV） | 30.6–31.5 FPS，0% 丢帧 | 真实内核 `ioctl` + `mmap` + `poll` + `CancelHandle` + 硬件控制 |

---

## 测试你的摄像头并提交报告

在本地运行一键硬件诊断工具即可测出你手头设备的实际帧率、抖动与控制支持度，欢迎提交到 [硬件兼容表 (HCL)](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md)：

```bash
cargo install rustcv-doctor && rustcv-doctor
# 或在本地仓库中直接运行：
cargo run -p rustcv-doctor --release
```

或运行完整的三平台全引导 QA 套件生成公开报告：

```bash
# Linux
./scripts/qa-linux.sh

# macOS
./scripts/qa-macos.sh

# Windows (PowerShell)
.\scripts\qa-windows.ps1
```
