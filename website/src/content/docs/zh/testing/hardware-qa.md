---
title: 硬件兼容与真机测试报告
description: RustCV 在 Linux (V4L2)、macOS (AVFoundation)、Windows (MSMF) 三大平台的实机验收报告与硬件兼容清单（HCL）。
---

RustCV `v0.4.0` 已通过全引导跨平台 QA 测试引擎（`tools/qa`）与 `rustcv-doctor`，在 **Linux（V4L2）**、**macOS（AVFoundation）**、**Windows（MediaFoundation / MSMF）** 三大桌面平台完成真机实测验证。

三端在自动化基线、0 丢帧稳态压测、动态分辨率热切换、多摄像头 `open_by_id` 切换以及破坏性 USB 热拔线 + 重插自动恢复测试中全部达成 **100% PASS（0 失败）**。

---

## `v0.4.0` 三平台验收总览

| 平台 | 测试系统 | 采集后端 | 验收结论 | 通过 / 失败 / 跳过 | 完整原始报告 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`linux-x86_64`** | Ubuntu 22.04.5 LTS（内核 6.8） | Linux V4L2（`ioctl` + `mmap`） | **PASS** | 20 / 0 / 1 *(未装 cmake/nasm)* | [`linux-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/linux-x86_64.md) |
| **`macos-x86_64`** | macOS 13.7.8（Darwin 22.6） | macOS AVFoundation | **PASS** | 20 / 0 / 0 | [`macos-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/macos-x86_64.md) |
| **`windows-x86_64`** | Windows 11（Build 26200.9457） | Windows MediaFoundation | **PASS** | 20 / 0 / 0 | [`windows-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/windows-x86_64.md) |

> GitHub 完整汇总矩阵：[`docs/test-reports/v0.4.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)

---

## 核心硬件量化实测数据（`v0.4.0`）

| 平台 | 主摄 720p `--max-fps` 5 秒压测 | 分辨率热切换（内置 / USB） | USB 热拔线检测（`OsmoPocket4`） | USB 重插自动恢复 |
| :--- | :--- | :--- | :---: | :--- |
| **Linux（V4L2）** | `1280x720` MJPG · **28.56 fps** · **0 丢帧** · p99 `36.53ms` | 内置 5/5 OK · USB 7/7 OK (`1080x1920↔1920x1080`) | **12 ms**（`V4L2 device hung up`） | 自动重连恢复 110 帧（**29.9 fps**） |
| **macOS（AVFoundation）** | `1280x720` BGRA32 · **26.07 fps** · **0 丢帧** · p99 `55.87ms` | FaceTime 20/20 OK · USB 23/23 OK | **3001 ms**（超时安全退出，无死锁崩溃） | 自动重连恢复 154 帧（**22.9 fps**） |
| **Windows（MSMF）** | `1280x720` NV12 · **28.73 fps** · **0 丢帧** · p99 `48.56ms` | 内置 20/20 OK · USB 19/19 OK | **6 ms**（`MSMF disconnect`） | 自动重连恢复 553 帧（**29.9 fps**） |

---

## 三平台检查项横向对比矩阵

| 检查项 | Linux | macOS | Windows |
| :--- | :---: | :---: | :---: |
| 全 Workspace 单元测试、Golden Reference 与稳态 0 堆分配门禁 | `PASS` | `PASS` | `PASS` |
| Feature 裁剪矩阵（`--no-default-features`、无头 `camera`、`ttf-font,tracing`） | `PASS` | `PASS` | `PASS` |
| 可选 SIMD `turbojpeg` 编解码测试 | `SKIP` | `PASS` | `PASS` |
| 无硬件 `v0.4.0` 示例冒烟（`custom_backend` / `cancel_timeout_rollback` / `colorimetry_and_limits` / `simulation`） | `PASS` | `PASS` | `PASS` |
| Rustdoc 严格门禁（`-D warnings`） | `PASS` | `PASS` | `PASS` |
| Linux 真实内核 `vivid` V4L2 驱动集成测试 | `PASS` | — | — |
| `Camera::list_devices()` 与 `rustcv-doctor`（`--no-capture`、3 秒、720p 5 秒压测） | `PASS` | `PASS` | `PASS` |
| 同步硬件控制 `CameraControls` 探测 | `PASS` | `PASS` | `PASS` |
| 实时画面预览与动态分辨率热切换（内置 + 外接 USB） | `PASS` | `PASS` | `PASS` |
| 破坏性 USB 热拔线检测与重插自动恢复显示 | `PASS` | `PASS` | `PASS` |
| 多摄像头 `open_by_id` 顺序切换（内置 + USB + 虚拟摄像头） | `PASS` | `PASS` | `PASS` |
| 系统相机隐私权限预检 | `PASS` | `PASS` | `PASS` |

---

## 已验证硬件兼容清单（HCL）

| 设备型号 | 系统与后端 | 验证模式 | 实测帧率与丢帧 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **DJI Osmo Pocket 4**（USB UVC） | Linux（V4L2）、macOS（AVFoundation）、Windows 11（MSMF） | `1920x1080`、`1080x1920`（MJPG / NV12 / BGRA32） | 29.6–30.7 FPS，0% 丢帧 | 热切分辨率 + USB 热拔线（Linux/Win 6–12ms）与自动重连恢复 |
| **USB2.0 FHD UVC WebCam**（内置 RGB + IR） | Linux（V4L2）、Windows 11（MSMF） | `640x480` YUYV/NV12、`1280x720` MJPG/NV12 | 28.0–31.3 FPS，0% 丢帧 | `CameraControls`、480p↔720p 热切、自动跳过 IR（`GREY`）节点 |
| **Orbbec Gemini 335**（RGB UVC） | Linux（V4L2）、macOS（AVFoundation）、Windows（MSMF） | `640x480`、`1280x720`（`max_fps`） | 60.0 FPS，0% 丢帧 | 与 OpenCV 5.1.0 对标验证一致 |
| **Apple FaceTime HD Camera**（内置） | macOS（AVFoundation） | `640x480`、`1280x720`（`BGRA32`） | 26.1–30.1 FPS，0% 丢帧 | 原生 `activeFormat` + `vImage` 缩放，20/20 热切通过 |
| **OBS Virtual Camera** | macOS（AVFoundation） | 原生虚拟流（`BGRA32`） | 20/20 帧正常 | 多摄像头 `open_by_id` 切换验证通过 |
| **Chicony USB2.0 HD / WED Camera** | Linux（Debian 13 V4L2） | `640x480` YUYV、`1280x720` / `1920x1080` MJPEG | 30.0 FPS，0% 丢帧 | 社区 Issue #11 / PR #12 实机验证 |
| **Linux `vivid` 虚拟内核驱动** | Linux（Ubuntu 22.04 + CI，V4L2） | `640x480` → `320x240`（YUYV） | 31.5 FPS，0% 丢帧 | 真实内核 `ioctl` + `mmap` + `poll` + `CancelHandle` + 硬件控制 |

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
