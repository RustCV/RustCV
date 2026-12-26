---
title: Windows (MSMF)
description: Pure-synchronous Windows Media Foundation camera backend.
---

The Windows backend uses `windows = "0.62"` Media Foundation (`IMFSourceReader` + `IMFSourceReaderCallback`) bridged to blocking `dequeue()` via `std::sync::{Mutex, Condvar}`—with **zero async runtime dependency**.

## Highlights

- **Deterministic Device Indexing**: Enumerates video capture devices via `MFEnumDeviceSources` and sorts symbolic links so index `0` is deterministic across runs.
- **2D Buffer Stride Handling**: Locks `IMF2DBuffer2` when available and handles both positive and negative (bottom-up) pitch across packed (`YUYV`, `BGR24`, `BGRA32`) and semi-planar (`NV12`) layouts.
- **Automatic Ref-Counted COM/MF Lifecycle**: Safely initializes and shuts down `CoInitializeEx` + `MFStartup` via atomic reference counting.
- **Format & Max-FPS Negotiation**: Uses the unified lexicographic negotiation policy (`explicit format → resolution → achievable/max FPS → format tie-breaker`) and reads back the actual driver-applied `IMFMediaType` via `GetCurrentMediaType`.
