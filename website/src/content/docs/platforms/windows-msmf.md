---
title: Windows (MSMF)
description: Pure-synchronous Windows Media Foundation camera backend.
---

The Windows backend uses `windows = "0.62"` Media Foundation (`IMFSourceReader` + `IMFSourceReaderCallback`) bridged to blocking `dequeue()` via `std::sync::{Mutex, Condvar}`—with **zero async runtime dependency**.

## Highlights

- **Deterministic Device Discovery & Controls**: Enumerates video capture devices via `MFEnumDeviceSources` sorted by symbolic link (`list_devices()` / `open_by_id()`), and exposes synchronous `CameraControls` via DirectShow `IAMCameraControl` and `IAMVideoProcAmp`.
- **Always-Latest `FrameSlot`, Disconnect & Timeout**: Uses `FrameSlot` to bridge `IMFSourceReaderCallback` with `.timeout(...)`, `CancelHandle::cancel()`, immediate `hrstatus` USB unplug detection (`CameraError::Disconnected`), and `E_ACCESSDENIED` → `CameraError::PermissionDenied`.
- **2D Buffer Stride & Bottom-Up Pitch Fix**: Locks `IMF2DBuffer2` when available and copies both positive and negative (bottom-up DIB) pitches in upright top-to-bottom order across packed (`YUYV`, `BGR24`, `BGRA32`) and semi-planar (`NV12`) layouts.
- **Thread-Safe COM & Serialized MF Lifecycle**: Serializes `MFStartup`/`MFShutdown` with a mutex guard and tracks per-thread COM ownership so `CoUninitialize` is never called across thread boundaries.
- **Format & Max-FPS Negotiation**: Uses the unified lexicographic negotiation policy (`explicit format → resolution → achievable/max FPS → format tie-breaker`) and reads back the actual driver-applied `IMFMediaType` via `GetCurrentMediaType`.
