//! Windows Media Foundation (MSMF) camera backend implementing [`CameraBackend`] and
//! [`CameraControls`].
//!
//! Hardened for production use with:
//! - Race-free `MFStartup`/`MFShutdown` reference counting + STA-safe COM apartment dispatch
//!   (`ScopedCom`, `run_in_mta`, and dedicated [`MtaActor`] worker thread so COM interfaces
//!   never leak onto caller threads or cross apartment boundaries),
//! - [`MsmfSampleQueue`] push-to-pull handoff with timeouts, [`CancelHandle`] wakeups, and
//!   `hrstatus.is_err()` USB disconnect signaling,
//! - Correct negative-pitch (`pitch < 0`) and padded-stride copy via `windows_buffer`,
//! - `E_ACCESSDENIED` → [`CameraError::PermissionDenied`] mapping,
//! - Stream-relative timestamp normalization to the host monotonic epoch, and
//! - Native UVC hardware controls via `IAMCameraControl` and `IAMVideoProcAmp`.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use windows::Win32::Foundation::{E_ACCESSDENIED, RPC_E_CHANGED_MODE};
use windows::Win32::Media::DirectShow::{
    CameraControl_Exposure, CameraControl_Flags_Auto, CameraControl_Flags_Manual,
    CameraControl_Focus, IAMCameraControl, IAMVideoProcAmp, VideoProcAmp_Flags_Auto,
    VideoProcAmp_Flags_Manual, VideoProcAmp_Gain, VideoProcAmp_WhiteBalance,
};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{
    CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_MULTITHREADED,
};
use windows_core::{implement, Interface, GUID, HSTRING, PWSTR};

use crate::backend::windows_buffer::{
    checked_calculate_buffer_size, copy_2d_rows_bounded_with_limit,
    copy_flat_buffer_strided_with_limit, max_payload_bytes_for_format, resolve_default_stride,
    select_first_video_stream, try_resize_frame_buf, validate_frame_allocation, BufferLockGuard,
    StreamProbe,
};
use crate::backend::windows_com::{
    decode_cotaskmem_utf16, run_in_mta, ComInitStatus, ComOps, MfRuntime, MtaActor, ScopedCom,
};
use crate::backend::windows_sync::{
    defer_teardown_until_idle, MediaTypeSnapshot, MfSessionToken, MsmfSampleQueue, MsmfStreamSync,
};
use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::hal::{
    monotonic_now_us, CameraBackend, CameraControls, CameraMode, CancelHandle, ColorRange,
    ColorSpace, DeviceInfo, PermissionStatus, RawFrame,
};
use crate::negotiate::{select_best_mode, FpsCapability, FrameRate, ModeCandidate};
use crate::pixel_format::PixelFormat;

// ─── Process-safe Media Foundation & COM runtime ────────────────────────────

#[derive(Clone, Copy)]
struct Win32ComOps;

static WIN32_COM_OPS: Win32ComOps = Win32ComOps;
static MF_RUNTIME: MfRuntime<Win32ComOps> = MfRuntime::new();

fn win32_ops() -> Arc<Win32ComOps> {
    static INSTANCE: OnceLock<Arc<Win32ComOps>> = OnceLock::new();
    Arc::clone(INSTANCE.get_or_init(|| Arc::new(Win32ComOps)))
}

impl ComOps for Win32ComOps {
    fn co_init_mta(&self) -> ComInitStatus {
        // SAFETY: Standard per-thread COM MTA initialization; `RPC_E_CHANGED_MODE` indicates
        // the caller thread is already initialized as STA and must not be uninitialized here.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_ok() {
            ComInitStatus::Owned
        } else if hr == RPC_E_CHANGED_MODE {
            ComInitStatus::AlreadySta
        } else {
            ComInitStatus::Err(win_err(windows_core::Error::from(hr)))
        }
    }

    fn co_uninit(&self) {
        // SAFETY: Only invoked by `ScopedCom` on the exact thread where `co_init_mta` returned `Owned`.
        unsafe { CoUninitialize() };
    }

    fn mf_startup(&self) -> Result<()> {
        // SAFETY: Serialized under `MF_RUNTIME` with COM already initialized on this thread.
        unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).map_err(win_err) }
    }

    fn mf_shutdown(&self) {
        // SAFETY: Serialized under `MF_RUNTIME` with COM active on this thread.
        unsafe {
            let _ = MFShutdown();
        }
    }
}

struct MfGuard<'a>(&'a Win32ComOps);

impl<'a> MfGuard<'a> {
    fn acquire(ops: &'a Win32ComOps, com: &ScopedCom<'a, Win32ComOps>) -> Result<Self> {
        MF_RUNTIME.acquire_mf(ops, com)?;
        Ok(Self(ops))
    }
}

impl Drop for MfGuard<'_> {
    fn drop(&mut self) {
        MF_RUNTIME.release_mf(self.0);
    }
}

fn win_err(e: windows_core::Error) -> CameraError {
    if e.code() == E_ACCESSDENIED {
        CameraError::PermissionDenied(format!(
            "Windows camera access denied — enable camera permission in Settings > Privacy > Camera ({e})"
        ))
    } else {
        CameraError::Io(std::io::Error::other(format!("MSMF error: {e}")))
    }
}

// ─── Pixel format GUID mapping ──────────────────────────────────────────────

#[allow(non_upper_case_globals)]
fn from_mf_guid(guid: &GUID) -> PixelFormat {
    match *guid {
        MFVideoFormat_YUY2 => PixelFormat::Yuyv,
        MFVideoFormat_NV12 => PixelFormat::Nv12,
        MFVideoFormat_RGB24 => PixelFormat::Bgr24,
        MFVideoFormat_RGB32 => PixelFormat::Bgra32,
        MFVideoFormat_MJPG => PixelFormat::Mjpeg,
        MFVideoFormat_P010 => PixelFormat::P010,
        _ => PixelFormat::Other(guid.data1),
    }
}

// ─── Windows Device Discovery & Permissions ─────────────────────────────────

/// Query Windows camera permission status by probing device enumeration and activation.
pub(crate) fn permission_status() -> PermissionStatus {
    let res = run_in_mta(win32_ops(), |com| {
        let _mf = MfGuard::acquire(&WIN32_COM_OPS, com)?;
        // SAFETY: Both COM (`com`) and Media Foundation (`_mf`) are active on this MTA thread.
        Ok(unsafe {
            match enumerate_device_entries() {
                Ok(entries) => {
                    if let Some((_, sym_link)) = entries.first() {
                        match create_media_source(sym_link) {
                            Ok(source) => {
                                let _guard = MediaSourceGuard(source);
                                PermissionStatus::Granted
                            }
                            Err(CameraError::PermissionDenied(_)) => PermissionStatus::Denied,
                            Err(_) => PermissionStatus::NotDetermined,
                        }
                    } else {
                        PermissionStatus::NotDetermined
                    }
                }
                Err(CameraError::PermissionDenied(_)) => PermissionStatus::Denied,
                Err(_) => PermissionStatus::NotDetermined,
            }
        })
    });
    res.unwrap_or(PermissionStatus::NotDetermined)
}

/// Enumerate all Media Foundation video capture devices with names, symbolic links, and modes.
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    run_in_mta(win32_ops(), |com| {
        let _mf = MfGuard::acquire(&WIN32_COM_OPS, com)?;
        // SAFETY: Both COM (`com`) and Media Foundation (`_mf`) are active on this MTA thread.
        unsafe { enumerate_device_infos() }
    })
}

unsafe fn enumerate_device_infos() -> Result<Vec<DeviceInfo>> {
    let entries = enumerate_device_entries()?;
    let mut out = Vec::with_capacity(entries.len());

    for (idx, (name, sym_link)) in entries.into_iter().enumerate() {
        let supported_modes = match create_media_source(&sym_link) {
            Ok(source) => {
                let guard = MediaSourceGuard(source);
                enumerate_modes_for_source(&guard.0).unwrap_or_default()
            }
            Err(_) => Vec::new(),
        };
        out.push(DeviceInfo {
            index: idx as u32,
            name,
            id: sym_link,
            bus_info: None,
            supported_modes,
        });
    }
    Ok(out)
}

unsafe fn find_first_video_stream_handler(source: &IMFMediaSource) -> Result<IMFMediaTypeHandler> {
    let pd = source.CreatePresentationDescriptor().map_err(win_err)?;
    let stream_count = pd.GetStreamDescriptorCount().map_err(win_err)?;
    let (_idx, handler) = select_first_video_stream(stream_count, |idx| {
        // SAFETY: `pd` is a valid `IMFPresentationDescriptor` owned by this function,
        // `idx < stream_count`, and Media Foundation is active on this thread.
        unsafe {
            let mut selected = false.into();
            let mut sd = None;
            if pd
                .GetStreamDescriptorByIndex(idx, &mut selected, &mut sd)
                .is_err()
            {
                return Ok(StreamProbe::Unavailable);
            }
            let Some(sd) = sd else {
                return Ok(StreamProbe::Unavailable);
            };
            let Ok(handler) = sd.GetMediaTypeHandler() else {
                return Ok(StreamProbe::Unavailable);
            };
            match handler.GetMajorType() {
                Ok(major) if major == MFMediaType_Video => Ok(StreamProbe::Video(handler)),
                Ok(_) => Ok(StreamProbe::NonVideo),
                Err(_) => {
                    let type_count = handler.GetMediaTypeCount().unwrap_or(0);
                    for type_idx in 0..type_count {
                        let Ok(mt) = handler.GetMediaTypeByIndex(type_idx) else {
                            continue;
                        };
                        if mt.GetGUID(&MF_MT_MAJOR_TYPE).ok() == Some(MFMediaType_Video) {
                            return Ok(StreamProbe::Video(handler));
                        }
                    }
                    Ok(StreamProbe::NonVideo)
                }
            }
        }
    })?;
    Ok(handler)
}

unsafe fn enumerate_modes_for_source(source: &IMFMediaSource) -> Result<Vec<CameraMode>> {
    let handler = find_first_video_stream_handler(source)?;
    let count = handler.GetMediaTypeCount().map_err(win_err)?;

    let mut modes = Vec::new();
    for i in 0..count {
        let Ok(mt) = handler.GetMediaTypeByIndex(i) else {
            continue;
        };
        if mt.GetGUID(&MF_MT_MAJOR_TYPE).ok() != Some(MFMediaType_Video) {
            continue;
        }
        let Ok(subtype) = mt.GetGUID(&MF_MT_SUBTYPE) else {
            continue;
        };
        let Ok(frame_size) = mt.GetUINT64(&MF_MT_FRAME_SIZE) else {
            continue;
        };
        let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
        let h = (frame_size & 0xFFFF_FFFF) as u32;
        if w == 0 || h == 0 {
            continue;
        }
        let fps = parse_mf_frame_rate(&mt).map_or(0, FrameRate::rounded_fps);
        let mode = CameraMode {
            width: w,
            height: h,
            min_fps: fps,
            max_fps: fps,
            pixel_format: from_mf_guid(&subtype),
        };
        if !modes.contains(&mode) {
            modes.push(mode);
        }
    }
    Ok(modes)
}

// ─── Thread-safe COM wrappers ───────────────────────────────────────────────

#[derive(Clone)]
struct SendableSample(IMFSample);
// SAFETY: `IMFSample` is an MTA COM object safe to transfer between threads.
unsafe impl Send for SendableSample {}

#[derive(Clone)]
struct SendableSourceReader(IMFSourceReader);
// SAFETY: `IMFSourceReader` in async callback mode is thread-safe across MTA threads.
unsafe impl Send for SendableSourceReader {}
unsafe impl Sync for SendableSourceReader {}

struct MediaSourceGuard(IMFMediaSource);

impl Drop for MediaSourceGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid `IMFMediaSource`; `Shutdown` releases kernel handles cleanly.
        unsafe {
            let _ = self.0.Shutdown();
        }
    }
}

/// Transfer wrapper allowing an MTA-created [`MediaSourceGuard`] to be moved onto a dedicated
/// MTA teardown helper thread when `prepare_shutdown()` times out with callbacks still active.
struct DeferredMediaSource(MediaSourceGuard);

// SAFETY: `MediaSourceGuard` is created exclusively inside the process's MTA COM apartment
// and is only dropped inside an active MTA `ScopedCom` scope after all active callbacks drain.
unsafe impl Send for DeferredMediaSource {}

struct SharedState {
    samples: MsmfSampleQueue<SendableSample>,
    sync: MsmfStreamSync<SendableSourceReader>,
    sequence: AtomicU64,
    requested_pixel_format: Option<PixelFormat>,
}

#[implement(IMFSourceReaderCallback)]
struct MsmfCallback {
    shared: Arc<SharedState>,
}

impl MsmfCallback {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared }
    }
}

impl IMFSourceReaderCallback_Impl for MsmfCallback_Impl {
    fn OnReadSample(
        &self,
        hrstatus: windows_core::HRESULT,
        _dwstreamindex: u32,
        dwstreamflags: u32,
        lltimestamp: i64,
        psample: windows_core::Ref<'_, IMFSample>,
    ) -> windows_core::Result<()> {
        let Some(cb_guard) = self.shared.sync.enter_read_sample() else {
            return Ok(());
        };
        let cb_gen = cb_guard.generation();

        if hrstatus.is_err() {
            // Wake any blocked `dequeue()` immediately on USB disconnect or stream failure.
            if self.shared.sync.mark_error_if_running_for(cb_gen) {
                self.shared.samples.set_disconnected(format!(
                    "MSMF OnReadSample failed (HRESULT 0x{:08x})",
                    hrstatus.0 as u32
                ));
            }
            return Ok(());
        }

        if (dwstreamflags & (MF_SOURCE_READERF_ERROR.0 as u32)) != 0 {
            if self.shared.sync.mark_error_if_running_for(cb_gen) {
                self.shared
                    .samples
                    .set_disconnected("MSMF stream reported MF_SOURCE_READERF_ERROR");
            }
            return Ok(());
        }

        if (dwstreamflags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
            if self.shared.sync.mark_error_if_running_for(cb_gen) {
                self.shared
                    .samples
                    .set_disconnected("MSMF stream ended unexpectedly (ENDOFSTREAM)");
            }
            return Ok(());
        }

        let new_mt = if (dwstreamflags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32)) != 0
        {
            self.shared
                .sync
                .can_reissue_read_sample_for(cb_gen)
                .and_then(|reader| {
                    // SAFETY: `reader` is alive via upgraded `Arc` and Media Foundation is active.
                    unsafe {
                        query_reader_media_type_snapshot(
                            &reader.0,
                            self.shared.requested_pixel_format,
                        )
                    }
                })
        } else {
            None
        };

        // Guard sample/media-type publication against a stale callback from an earlier run.
        if self.shared.sync.is_generation_active(cb_gen) {
            if let Some(psample) = psample.as_ref() {
                let arrival = monotonic_now_us();
                let seq = self.shared.sequence.fetch_add(1, Ordering::Relaxed) + 1;
                let _ = self.shared.samples.push_sample(
                    SendableSample(psample.clone()),
                    seq,
                    lltimestamp,
                    arrival,
                    new_mt,
                );
            } else if let Some(mt) = new_mt {
                self.shared.samples.record_pending_media_type(mt);
            }
        }

        if let Some(reader) = self.shared.sync.can_reissue_read_sample_for(cb_gen) {
            // SAFETY: `reader` is alive via upgraded `Arc`; requests the next async sample.
            let next_res = unsafe {
                reader.0.ReadSample(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    0,
                    None,
                    None,
                    None,
                    None,
                )
            };
            if let Err(err) = next_res {
                if self.shared.sync.mark_error_if_running_for(cb_gen) {
                    self.shared
                        .samples
                        .set_disconnected(format!("MSMF ReadSample re-issue failed: {err}"));
                }
            }
        }
        Ok(())
    }

    fn OnFlush(&self, _: u32) -> windows_core::Result<()> {
        let _cb_guard = self.shared.sync.enter_any_callback();
        self.shared.sync.notify_flush();
        Ok(())
    }

    fn OnEvent(&self, _: u32, _: windows_core::Ref<'_, IMFMediaEvent>) -> windows_core::Result<()> {
        let _cb_guard = self.shared.sync.enter_any_callback();
        Ok(())
    }
}

// ─── MsmfActorState & MsmfBackend ───────────────────────────────────────────

struct OpenOutcome {
    resolved: ResolvedConfig,
    shared: Arc<SharedState>,
    stride: usize,
    default_stride: i32,
    total_size: usize,
    color_space: ColorSpace,
    color_range: ColorRange,
}

struct CopyRequest {
    sample: SendableSample,
    buf: Vec<u8>,
    height: u32,
    stride: usize,
    default_stride: i32,
    pixel_format: PixelFormat,
    max_bytes: usize,
}

/// `!Send` COM-owning state residing exclusively on [`MsmfBackend`]'s dedicated MTA worker thread.
struct MsmfActorState {
    media_source: Option<MediaSourceGuard>,
    reader: Option<Arc<SendableSourceReader>>,
    shared: Option<Arc<SharedState>>,
    mf_token: Option<Arc<MfSessionToken>>,
}

impl MsmfActorState {
    fn new() -> Result<Self> {
        let com = ScopedCom::acquire(&WIN32_COM_OPS)?;
        MF_RUNTIME.acquire_mf(&WIN32_COM_OPS, &com)?;
        // Dispatch the final `1 -> 0` `MFShutdown()` onto a dedicated non-MF MTA helper
        // thread because the last `Arc<MfSessionToken>` may be dropped by `MsmfCallback`
        // on a Media Foundation work queue thread (where calling `MFShutdown()` deadlocks).
        let mf_token = Arc::new(MfSessionToken::new(|| {
            MfRuntime::release_mf_deferred(&MF_RUNTIME, win32_ops());
        }));
        Ok(Self {
            media_source: None,
            reader: None,
            shared: None,
            mf_token: Some(mf_token),
        })
    }

    fn release_current(&mut self) {
        self.stop();
        let drained = self
            .shared
            .as_ref()
            .is_none_or(|shared| shared.sync.prepare_shutdown());
        let reader = self.reader.take();
        let media_source = self.media_source.take();
        let shared = self.shared.take();

        if drained {
            // All callbacks have exited: tear down in strict COM order
            // (reader -> media_source::Shutdown -> shared).
            drop(reader);
            drop(media_source);
            drop(shared);
            return;
        }

        #[cfg(feature = "tracing")]
        tracing::warn!(
            "MSMF callback drain exceeded timeout; deferring reader/media_source teardown until callbacks exit"
        );

        // Callbacks are still active on MF work queue threads: never call
        // `IMFMediaSource::Shutdown()` concurrently with live callbacks. Hand ownership to a
        // dedicated MTA helper thread that waits until `active_callbacks == 0` before dropping
        // `reader`, `media_source`, and `shared` in strict order.
        if let Some(shared) = shared {
            let deferred_source = media_source.map(DeferredMediaSource);
            defer_teardown_until_idle(
                shared,
                |s| &s.sync,
                (reader, deferred_source),
                |(reader, deferred_source), shared| {
                    let _com = ScopedCom::acquire(&WIN32_COM_OPS);
                    drop(reader);
                    drop(deferred_source);
                    drop(shared);
                },
            );
        } else {
            drop(reader);
            drop(media_source);
        }
    }

    fn open(
        &mut self,
        device: &str,
        config: &CameraConfig,
        cancel: CancelHandle,
    ) -> Result<OpenOutcome> {
        self.release_current();

        // SAFETY: Media Foundation and MTA COM are active on this actor thread.
        let entries = unsafe { enumerate_device_entries()? };
        let sym_link = entries
            .iter()
            .find(|(_, link)| link == device)
            .map(|(_, link)| link.clone())
            .or_else(|| {
                device
                    .parse::<usize>()
                    .ok()
                    .and_then(|idx| entries.get(idx).map(|(_, link)| link.clone()))
            })
            .ok_or_else(|| {
                CameraError::DeviceNotFound(format!(
                    "no camera matching '{device}' (found {} devices)",
                    entries.len()
                ))
            })?;

        // SAFETY: `sym_link` is a valid symbolic link returned by `MFEnumDeviceSources`.
        let media_source = MediaSourceGuard(unsafe { create_media_source(&sym_link)? });
        let negotiated = negotiate_format(&media_source.0, config)?;

        let shared = Arc::new(SharedState {
            samples: MsmfSampleQueue::with_cancel_handle(cancel),
            sync: MsmfStreamSync::new(self.mf_token.clone()),
            sequence: AtomicU64::new(0),
            requested_pixel_format: config.requested_pixel_format(),
        });

        let mut actual_fps = negotiated.fps;
        let callback: IMFSourceReaderCallback = MsmfCallback::new(shared.clone()).into();
        let mut applied_mt_ref: Option<IMFMediaType> = None;
        // SAFETY: All COM interfaces are valid, created on this MTA thread, and owned until dropped.
        let source_reader = unsafe {
            let mut attr: Option<IMFAttributes> = None;
            MFCreateAttributes(&mut attr, 1).map_err(win_err)?;
            let attr = attr.ok_or_else(|| {
                CameraError::Io(std::io::Error::other("Failed to create IMFAttributes"))
            })?;
            attr.SetUnknown(
                &MF_SOURCE_READER_ASYNC_CALLBACK,
                &callback.cast::<windows_core::IUnknown>().map_err(win_err)?,
            )
            .map_err(win_err)?;

            let reader = MFCreateSourceReaderFromMediaSource(&media_source.0, Some(&attr))
                .map_err(win_err)?;
            reader
                .SetCurrentMediaType(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    None,
                    &negotiated.media_type,
                )
                .map_err(win_err)?;

            if let Ok(applied_mt) =
                reader.GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
            {
                if let Some(rate) = parse_mf_frame_rate(&applied_mt) {
                    actual_fps = rate.rounded_fps();
                }
                applied_mt_ref = Some(applied_mt);
            }

            reader
        };

        let reader_arc = Arc::new(SendableSourceReader(source_reader));
        shared.sync.set_reader(&reader_arc);

        let snap_mt = applied_mt_ref.as_ref().unwrap_or(&negotiated.media_type);
        // SAFETY: `snap_mt` is a valid `IMFMediaType` owned on this MTA thread.
        let snap = unsafe {
            parse_media_type_snapshot(
                snap_mt,
                negotiated.width,
                negotiated.height,
                negotiated.format,
                config.requested_pixel_format(),
            )
        };
        let (stride, total_size) = validate_frame_allocation(
            snap.width,
            snap.height,
            snap.pixel_format,
            config.decode_limits_config(),
        )?;

        self.media_source = Some(media_source);
        self.reader = Some(reader_arc);
        self.shared = Some(Arc::clone(&shared));
        shared.samples.close();

        Ok(OpenOutcome {
            resolved: ResolvedConfig {
                width: snap.width,
                height: snap.height,
                fps: actual_fps,
                pixel_format: snap.pixel_format,
                buffer_count: 1,
            },
            shared,
            stride,
            default_stride: snap.default_stride,
            total_size,
            color_space: snap.color_space,
            color_range: snap.color_range,
        })
    }

    fn start(&mut self) -> Result<bool> {
        let reader = self.reader.as_ref().ok_or(CameraError::StreamNotStarted)?;
        let shared = self.shared.as_ref().ok_or(CameraError::StreamNotStarted)?;

        if !shared.sync.try_begin_start() {
            return Ok(false);
        }

        shared.samples.reset();

        // SAFETY: `reader` is valid on this MTA thread and async callback is attached.
        let read_res = unsafe {
            reader.0.ReadSample(
                MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                0,
                None,
                None,
                None,
                None,
            )
        };
        if let Err(err) = read_res {
            shared.sync.abort_start();
            shared.samples.close();
            return Err(win_err(err));
        }
        Ok(true)
    }

    fn stop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.samples.close();
            let reader_ref = self.reader.as_ref();
            shared.sync.stop_with_flush(Duration::from_millis(500), || {
                if let Some(reader) = reader_ref {
                    // SAFETY: Flushing cancels pending async ReadSample callbacks cleanly on MTA.
                    unsafe { reader.0.Flush(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32) }.is_ok()
                } else {
                    false
                }
            });
        }
    }

    fn process_sample(mut req: CopyRequest) -> (Result<usize>, Vec<u8>) {
        let res = Self::copy_sample(
            &req.sample.0,
            &mut req.buf,
            req.height,
            req.stride,
            req.default_stride,
            req.pixel_format,
            req.max_bytes,
        );
        (res, req.buf)
    }

    fn copy_sample(
        sample: &IMFSample,
        frame_buf: &mut Vec<u8>,
        height: u32,
        stride: usize,
        default_stride: i32,
        pixel_format: PixelFormat,
        max_bytes: usize,
    ) -> Result<usize> {
        // SAFETY: `sample` is a valid COM `IMFSample` returned by Media Foundation.
        unsafe {
            let buf_count = sample.GetBufferCount().map_err(win_err)?;
            let buffer = if buf_count == 0 {
                return Err(CameraError::DecodeError(
                    "MSMF sample has zero buffers".into(),
                ));
            } else if buf_count == 1 {
                sample.GetBufferByIndex(0).map_err(win_err)?
            } else {
                sample.ConvertToContiguousBuffer().map_err(win_err)?
            };

            // Only use the 2D lock fast path when `IMF2DBuffer2::Lock2DSize` is available,
            // because it supplies explicit `(buf_start, buf_len)` allocation bounds.
            // Buffers implementing only `IMF2DBuffer` (whose `Lock2D` omits allocation bounds)
            // fall through to `IMFMediaBuffer::Lock`, which always yields bounded `(ptr, len)`
            // for `copy_flat_buffer_strided_with_limit`.
            if stride > 0 && !matches!(pixel_format, PixelFormat::Mjpeg | PixelFormat::Other(_)) {
                if let Ok(buffer2d) = buffer.cast::<IMF2DBuffer2>() {
                    let (mut scanline0, mut pitch, mut buf_start, mut buf_len) =
                        (std::ptr::null_mut(), 0i32, std::ptr::null_mut(), 0u32);
                    buffer2d
                        .Lock2DSize(
                            MF2DBuffer_LockFlags_Read,
                            &mut scanline0,
                            &mut pitch,
                            &mut buf_start,
                            &mut buf_len,
                        )
                        .map_err(win_err)?;
                    let _unlock_2d = BufferLockGuard::new(|| {
                        // SAFETY: `Lock2DSize` succeeded above and `buffer2d` outlives `_unlock_2d`.
                        let _ = unsafe { buffer2d.Unlock2D() };
                    });
                    return copy_2d_rows_bounded_with_limit(
                        scanline0.cast_const(),
                        pitch,
                        (buf_start.cast_const(), buf_len as usize),
                        frame_buf,
                        height,
                        stride,
                        pixel_format,
                        max_bytes,
                    );
                }
            }

            let (mut ptr, mut len) = (std::ptr::null_mut(), 0u32);
            buffer
                .Lock(&mut ptr, None, Some(&mut len))
                .map_err(win_err)?;
            let _unlock_flat = BufferLockGuard::new(|| {
                // SAFETY: `Lock` succeeded above and `buffer` outlives `_unlock_flat`.
                let _ = unsafe { buffer.Unlock() };
            });
            copy_flat_buffer_strided_with_limit(
                ptr.cast_const(),
                len as usize,
                frame_buf,
                height,
                stride,
                default_stride,
                pixel_format,
                max_bytes,
            )
        }
    }

    fn cam_control(&self) -> Result<IAMCameraControl> {
        let src = self
            .media_source
            .as_ref()
            .ok_or_else(|| CameraError::ControlNotSupported("no media source".to_string()))?;
        src.0.cast::<IAMCameraControl>().map_err(|e| {
            CameraError::ControlNotSupported(format!("IAMCameraControl unavailable: {e}"))
        })
    }

    fn video_proc_amp(&self) -> Result<IAMVideoProcAmp> {
        let src = self
            .media_source
            .as_ref()
            .ok_or_else(|| CameraError::ControlNotSupported("no media source".to_string()))?;
        src.0.cast::<IAMVideoProcAmp>().map_err(|e| {
            CameraError::ControlNotSupported(format!("IAMVideoProcAmp unavailable: {e}"))
        })
    }

    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        let ctrl = self.cam_control()?;
        let cur = crate::backend::control_helpers::resolve_windows_auto_control_value(
            || {
                let (mut val, mut _flags) = (0i32, 0i32);
                // SAFETY: Valid COM interface queried from `IMFMediaSource` on the MTA actor thread.
                unsafe { ctrl.Get(CameraControl_Exposure.0, &mut val, &mut _flags) }
                    .map(|()| val)
                    .map_err(|e| CameraError::ControlNotSupported(format!("auto_exposure: {e}")))
            },
            || {
                let (mut lo, mut hi, mut step, mut def, mut _caps) = (0, 0, 0, 0, 0);
                // SAFETY: Valid COM interface queried from `IMFMediaSource` on the MTA actor thread.
                unsafe {
                    ctrl.GetRange(
                        CameraControl_Exposure.0,
                        &mut lo,
                        &mut hi,
                        &mut step,
                        &mut def,
                        &mut _caps,
                    )
                }
                .map(|()| (lo, hi, step, def))
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_exposure: {e}")))
            },
        )?;
        let flags = if enabled {
            CameraControl_Flags_Auto.0
        } else {
            CameraControl_Flags_Manual.0
        };
        // SAFETY: Valid COM interface queried from `IMFMediaSource` on the MTA actor thread.
        unsafe {
            ctrl.Set(CameraControl_Exposure.0, cur, flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_exposure: {e}")))
        }
    }

    fn auto_exposure(&self) -> Result<bool> {
        let ctrl = self.cam_control()?;
        let (mut _val, mut flags) = (0i32, 0i32);
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; out-pointers are stack locals.
        unsafe {
            ctrl.Get(CameraControl_Exposure.0, &mut _val, &mut flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_exposure: {e}")))?;
        }
        Ok((flags & CameraControl_Flags_Auto.0) != 0)
    }

    fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
        let ctrl = self.cam_control()?;
        // DirectShow CameraControl_Exposure is log2(seconds): e.g. -7 ≈ 1/128 s (7812 us).
        let sec = (exposure_us.max(1) as f64) / 1_000_000.0;
        let log2_val = sec.log2().round() as i32;
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; all out-pointers are valid stack locals.
        unsafe {
            let (mut lo, mut hi, mut step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
            let clamped = if ctrl
                .GetRange(
                    CameraControl_Exposure.0,
                    &mut lo,
                    &mut hi,
                    &mut step,
                    &mut _def,
                    &mut _caps,
                )
                .is_ok()
            {
                crate::backend::control_helpers::snap_clamped_control_value(
                    i64::from(log2_val),
                    lo,
                    hi,
                    step,
                )
            } else {
                log2_val
            };
            ctrl.Set(
                CameraControl_Exposure.0,
                clamped,
                CameraControl_Flags_Manual.0,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("exposure_us: {e}")))
        }
    }

    fn exposure_us(&self) -> Result<u32> {
        let ctrl = self.cam_control()?;
        let (mut val, mut _flags) = (0i32, 0i32);
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; out-pointers are stack locals.
        unsafe {
            ctrl.Get(CameraControl_Exposure.0, &mut val, &mut _flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("exposure_us: {e}")))?;
        }
        let us = (2.0f64.powi(val) * 1_000_000.0).round();
        Ok(us.clamp(1.0, u32::MAX as f64) as u32)
    }

    fn set_gain(&mut self, gain: f32) -> Result<()> {
        let amp = self.video_proc_amp()?;
        let (mut lo, mut hi, mut step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; all out-pointers are stack locals.
        unsafe {
            amp.GetRange(
                VideoProcAmp_Gain.0,
                &mut lo,
                &mut hi,
                &mut step,
                &mut _def,
                &mut _caps,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("gain: {e}")))?;
            let raw =
                crate::backend::control_helpers::snap_normalized_control_value(gain, lo, hi, step);
            amp.Set(VideoProcAmp_Gain.0, raw, VideoProcAmp_Flags_Manual.0)
                .map_err(|e| CameraError::ControlNotSupported(format!("gain: {e}")))
        }
    }

    fn gain(&self) -> Result<f32> {
        let amp = self.video_proc_amp()?;
        let (mut lo, mut hi, mut _step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
        let (mut cur, mut _flags) = (0, 0);
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; all out-pointers are stack locals.
        unsafe {
            amp.GetRange(
                VideoProcAmp_Gain.0,
                &mut lo,
                &mut hi,
                &mut _step,
                &mut _def,
                &mut _caps,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("gain: {e}")))?;
            amp.Get(VideoProcAmp_Gain.0, &mut cur, &mut _flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("gain: {e}")))?;
        }
        let span = (i64::from(hi) - i64::from(lo)).max(1) as f64;
        let offset = (i64::from(cur) - i64::from(lo)) as f64;
        Ok((offset / span).clamp(0.0, 1.0) as f32)
    }

    fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
        let ctrl = self.cam_control()?;
        let cur = crate::backend::control_helpers::resolve_windows_auto_control_value(
            || {
                let (mut val, mut _flags) = (0i32, 0i32);
                // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; out-pointers are stack locals.
                unsafe { ctrl.Get(CameraControl_Focus.0, &mut val, &mut _flags) }
                    .map(|()| val)
                    .map_err(|e| CameraError::ControlNotSupported(format!("auto_focus: {e}")))
            },
            || {
                let (mut lo, mut hi, mut step, mut def, mut _caps) = (0, 0, 0, 0, 0);
                // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; out-pointers are stack locals.
                unsafe {
                    ctrl.GetRange(
                        CameraControl_Focus.0,
                        &mut lo,
                        &mut hi,
                        &mut step,
                        &mut def,
                        &mut _caps,
                    )
                }
                .map(|()| (lo, hi, step, def))
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_focus: {e}")))
            },
        )?;
        let flags = if enabled {
            CameraControl_Flags_Auto.0
        } else {
            CameraControl_Flags_Manual.0
        };
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface on the MTA actor thread.
        unsafe {
            ctrl.Set(CameraControl_Focus.0, cur, flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_focus: {e}")))
        }
    }

    fn set_focus(&mut self, focus: f32) -> Result<()> {
        let ctrl = self.cam_control()?;
        let (mut lo, mut hi, mut step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; all out-pointers are stack locals.
        unsafe {
            ctrl.GetRange(
                CameraControl_Focus.0,
                &mut lo,
                &mut hi,
                &mut step,
                &mut _def,
                &mut _caps,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("focus: {e}")))?;
            let raw =
                crate::backend::control_helpers::snap_normalized_control_value(focus, lo, hi, step);
            ctrl.Set(CameraControl_Focus.0, raw, CameraControl_Flags_Manual.0)
                .map_err(|e| CameraError::ControlNotSupported(format!("focus: {e}")))
        }
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        let amp = self.video_proc_amp()?;
        let cur = crate::backend::control_helpers::resolve_windows_auto_control_value(
            || {
                let (mut val, mut _flags) = (0i32, 0i32);
                // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; out-pointers are stack locals.
                unsafe { amp.Get(VideoProcAmp_WhiteBalance.0, &mut val, &mut _flags) }
                    .map(|()| val)
                    .map_err(|e| {
                        CameraError::ControlNotSupported(format!("auto_white_balance: {e}"))
                    })
            },
            || {
                let (mut lo, mut hi, mut step, mut def, mut _caps) = (0, 0, 0, 0, 0);
                // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; out-pointers are stack locals.
                unsafe {
                    amp.GetRange(
                        VideoProcAmp_WhiteBalance.0,
                        &mut lo,
                        &mut hi,
                        &mut step,
                        &mut def,
                        &mut _caps,
                    )
                }
                .map(|()| (lo, hi, step, def))
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_white_balance: {e}")))
            },
        )?;
        let flags = if enabled {
            VideoProcAmp_Flags_Auto.0
        } else {
            VideoProcAmp_Flags_Manual.0
        };
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface on the MTA actor thread.
        unsafe {
            amp.Set(VideoProcAmp_WhiteBalance.0, cur, flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_white_balance: {e}")))
        }
    }

    fn set_white_balance_kelvin(&mut self, kelvin: u32) -> Result<()> {
        let amp = self.video_proc_amp()?;
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; all out-pointers are stack locals.
        unsafe {
            let (mut lo, mut hi, mut step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
            let raw = if amp
                .GetRange(
                    VideoProcAmp_WhiteBalance.0,
                    &mut lo,
                    &mut hi,
                    &mut step,
                    &mut _def,
                    &mut _caps,
                )
                .is_ok()
            {
                crate::backend::control_helpers::snap_clamped_control_value(
                    i64::from(kelvin),
                    lo,
                    hi,
                    step,
                )
            } else {
                kelvin.min(i32::MAX as u32) as i32
            };
            amp.Set(
                VideoProcAmp_WhiteBalance.0,
                raw,
                VideoProcAmp_Flags_Manual.0,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("white_balance_kelvin: {e}")))
        }
    }
}

impl Drop for MsmfActorState {
    fn drop(&mut self) {
        self.release_current();
        self.mf_token = None;
    }
}

/// Windows Media Foundation (MSMF) synchronous camera capture backend.
///
/// All non-agile COM interfaces (`IMFMediaSource`, `IMFSourceReader`, `IAMCameraControl`,
/// `IAMVideoProcAmp`) are confined to an exclusive MTA worker thread via [`MtaActor`],
/// making `MsmfBackend` sound to `Send` across arbitrary caller threads (including STA GUI
/// threads and uninitialized worker threads) without mutating caller COM apartments.
pub struct MsmfBackend {
    actor: Option<MtaActor<MsmfActorState>>,
    shared: Option<Arc<SharedState>>,
    cancel: CancelHandle,
    timeout: Option<Duration>,
    decode_limits: crate::config::FrameDecodeLimits,
    frame_buf: Vec<u8>,
    frame_len: usize,
    width: u32,
    height: u32,
    stride: usize,
    default_stride: i32,
    pixel_format: PixelFormat,
    color_space: ColorSpace,
    color_range: ColorRange,
    sequence: u64,
    /// Epoch anchor `(first_stream_us, first_host_us)` for monotonic timestamp normalization.
    ts_anchor: Option<(u64, u64)>,
}

impl Default for MsmfBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MsmfBackend {
    /// Create a new uninitialized Windows MSMF backend.
    pub fn new() -> Self {
        Self {
            actor: None,
            shared: None,
            cancel: CancelHandle::new(),
            timeout: None,
            decode_limits: crate::config::FrameDecodeLimits::default(),
            frame_buf: Vec::new(),
            frame_len: 0,
            width: 0,
            height: 0,
            stride: 0,
            default_stride: 0,
            pixel_format: PixelFormat::Yuyv,
            color_space: ColorSpace::Unknown,
            color_range: ColorRange::Unknown,
            sequence: 0,
            ts_anchor: None,
        }
    }

    fn release_current(&mut self) {
        if let Some(actor) = &self.actor {
            let _ = actor.exec(|st| st.release_current());
        }
        self.shared = None;
        self.ts_anchor = None;
        self.default_stride = 0;
    }

    fn with_actor<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut MsmfActorState) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let actor = self
            .actor
            .as_ref()
            .ok_or_else(|| CameraError::ControlNotSupported("no media source".to_string()))?;
        actor.exec(f)?
    }
}

impl CameraBackend for MsmfBackend {
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        self.release_current();
        self.cancel.reset();
        self.timeout = config.timeout_duration();
        self.decode_limits = config.decode_limits_config();

        if self.actor.is_none() {
            self.actor = Some(MtaActor::spawn(win32_ops(), MsmfActorState::new)?);
        }
        let actor = self
            .actor
            .as_ref()
            .ok_or_else(|| CameraError::Io(std::io::Error::other("MSMF MTA actor unavailable")))?;

        let device_owned = device.to_string();
        let config_owned = config.clone();
        let cancel_clone = self.cancel.clone();
        let outcome =
            actor.exec(move |st| st.open(&device_owned, &config_owned, cancel_clone))??;

        let max_bytes =
            max_payload_bytes_for_format(self.decode_limits, outcome.resolved.pixel_format);
        self.frame_buf.clear();
        try_resize_frame_buf(&mut self.frame_buf, outcome.total_size, max_bytes)?;
        self.shared = Some(outcome.shared);
        self.frame_len = 0;
        self.width = outcome.resolved.width;
        self.height = outcome.resolved.height;
        self.stride = outcome.stride;
        self.default_stride = outcome.default_stride;
        self.pixel_format = outcome.resolved.pixel_format;
        self.color_space = outcome.color_space;
        self.color_range = outcome.color_range;
        self.sequence = 0;
        self.ts_anchor = None;

        Ok(outcome.resolved)
    }

    fn start(&mut self) -> Result<()> {
        let actor = self.actor.as_ref().ok_or(CameraError::StreamNotStarted)?;
        if self.shared.is_none() {
            return Err(CameraError::StreamNotStarted);
        }
        if actor.exec(|st| st.start())?? {
            self.ts_anchor = None;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if let Some(actor) = &self.actor {
            actor.exec(|st| st.stop())?;
        }
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        let shared = self
            .shared
            .as_ref()
            .ok_or(CameraError::StreamNotStarted)?
            .clone();
        let actor = self.actor.as_ref().ok_or(CameraError::StreamNotStarted)?;

        let env = shared.samples.take_timeout(self.timeout)?;
        if let Some(mt) = env.media_type {
            let (validated_stride, total_size) = validate_frame_allocation(
                mt.width,
                mt.height,
                mt.pixel_format,
                self.decode_limits,
            )?;
            let max_bytes = max_payload_bytes_for_format(self.decode_limits, mt.pixel_format);
            try_resize_frame_buf(&mut self.frame_buf, total_size, max_bytes)?;
            self.width = mt.width;
            self.height = mt.height;
            self.stride = validated_stride;
            self.default_stride = mt.default_stride;
            self.pixel_format = mt.pixel_format;
            self.color_space = mt.color_space;
            self.color_range = mt.color_range;
        }

        let max_bytes = max_payload_bytes_for_format(self.decode_limits, self.pixel_format);
        let req = CopyRequest {
            sample: env.sample,
            buf: std::mem::take(&mut self.frame_buf),
            height: self.height,
            stride: self.stride,
            default_stride: self.default_stride,
            pixel_format: self.pixel_format,
            max_bytes,
        };

        let (copy_res, returned_buf) =
            actor.exec(move |_st| MsmfActorState::process_sample(req))?;
        self.frame_buf = returned_buf;
        self.frame_len = copy_res?;
        self.sequence = env.sequence;

        let raw_stream_us = (env.timestamp_100ns.max(0) as u64) / 10;
        let (normalized_sensor_us, clock_domain) =
            crate::backend::windows_sync::normalize_stream_timestamp(
                &mut self.ts_anchor,
                raw_stream_us,
                env.host_arrival_us,
            );

        Ok(RawFrame {
            index: 0,
            data: &self.frame_buf[..self.frame_len],
            width: self.width,
            height: self.height,
            stride: self.stride,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            sensor_timestamp_us: normalized_sensor_us,
            host_arrival_timestamp_us: env.host_arrival_us,
            clock_domain,
            color_space: self.color_space,
            color_range: self.color_range,
            metadata: None,
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel.clone())
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        if self.shared.is_some() && self.actor.is_some() {
            Some(self)
        } else {
            None
        }
    }
}

impl CameraControls for MsmfBackend {
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        self.with_actor(move |st| st.set_auto_exposure(enabled))
    }

    fn auto_exposure(&self) -> Result<bool> {
        self.with_actor(|st| st.auto_exposure())
    }

    fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
        self.with_actor(move |st| st.set_exposure_us(exposure_us))
    }

    fn exposure_us(&self) -> Result<u32> {
        self.with_actor(|st| st.exposure_us())
    }

    fn set_gain(&mut self, gain: f32) -> Result<()> {
        self.with_actor(move |st| st.set_gain(gain))
    }

    fn gain(&self) -> Result<f32> {
        self.with_actor(|st| st.gain())
    }

    fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
        self.with_actor(move |st| st.set_auto_focus(enabled))
    }

    fn set_focus(&mut self, focus: f32) -> Result<()> {
        self.with_actor(move |st| st.set_focus(focus))
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        self.with_actor(move |st| st.set_auto_white_balance(enabled))
    }

    fn set_white_balance_kelvin(&mut self, kelvin: u32) -> Result<()> {
        self.with_actor(move |st| st.set_white_balance_kelvin(kelvin))
    }
}

impl Drop for MsmfBackend {
    fn drop(&mut self) {
        self.release_current();
        self.actor = None;
        self.shared = None;
    }
}

// ─── Device enumeration & format negotiation ────────────────────────────────

unsafe fn enumerate_device_entries() -> Result<Vec<(String, String)>> {
    let mut attributes = MaybeUninit::<Option<IMFAttributes>>::uninit();
    MFCreateAttributes(attributes.as_mut_ptr(), 1).map_err(win_err)?;
    let attributes = attributes
        .assume_init()
        .ok_or_else(|| CameraError::Io(std::io::Error::other("Failed to create attributes")))?;

    attributes
        .SetGUID(
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
        )
        .map_err(win_err)?;

    let mut pp_devices = MaybeUninit::<*mut Option<IMFActivate>>::uninit();
    let mut count = MaybeUninit::<u32>::uninit();
    MFEnumDeviceSources(&attributes, pp_devices.as_mut_ptr(), count.as_mut_ptr())
        .map_err(win_err)?;

    let pp_devices = pp_devices.assume_init();
    let count = count.assume_init();
    if count == 0 || pp_devices.is_null() {
        return Ok(Vec::new());
    }

    let slice = std::slice::from_raw_parts_mut(pp_devices, count as usize);
    let mut entries = Vec::with_capacity(count as usize);
    for activate_opt in slice {
        if let Some(device) = activate_opt.take() {
            let link = get_attribute_string(
                &device,
                MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
            );
            let name = get_attribute_string(&device, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME);
            if !link.is_empty() {
                entries.push((name, link));
            }
        }
    }
    CoTaskMemFree(Some(pp_devices as *const _));
    entries.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(entries)
}

/// Read a UTF-16 string attribute from an `IMFActivate` via `GetAllocatedString`.
///
/// Zero-initializes both FFI out-parameters before the COM call and delegates validation,
/// embedded/trailing NUL trimming, and unwind-safe `CoTaskMemFree` cleanup to
/// [`decode_cotaskmem_utf16`].
///
/// # Safety
///
/// `attr` must be a valid `IMFActivate` COM interface pointer for the current apartment.
unsafe fn get_attribute_string(attr: &IMFActivate, guid: GUID) -> String {
    let mut value = PWSTR::null();
    let mut length: u32 = 0;
    // SAFETY: `attr` is a valid `IMFActivate` pointer for the current apartment, and both
    // out-parameters are initialized writable stack locals.
    let hr = unsafe { attr.GetAllocatedString(&guid, &mut value, &mut length) };
    if hr.is_err() {
        // Defensive cleanup: if a faulty driver populated a valid aligned `value` before
        // returning an error, release the CoTaskMem allocation rather than leaking it.
        if !value.is_null() && value.as_ptr().is_aligned() {
            // SAFETY: Non-null, `u16`-aligned pointer written by `GetAllocatedString`.
            unsafe {
                CoTaskMemFree(Some(value.as_ptr().cast()));
            }
        }
        return String::new();
    }
    // SAFETY: `GetAllocatedString` succeeded, so any non-null, `u16`-aligned `value` is a
    // `CoTaskMem`-allocated UTF-16 buffer owned by this caller; `decode_cotaskmem_utf16`
    // validates null, alignment, and byte-length bounds before constructing a slice and
    // always frees valid non-null aligned pointers via the closure.
    unsafe {
        decode_cotaskmem_utf16(value.as_ptr(), length, |ptr| {
            // SAFETY: `ptr` is the non-null, `u16`-aligned `CoTaskMem` allocation returned
            // by `GetAllocatedString` above and is freed at most once.
            unsafe {
                CoTaskMemFree(Some(ptr.cast()));
            }
        })
    }
}

unsafe fn create_media_source(sym_link: &str) -> Result<IMFMediaSource> {
    let mut attributes = None;
    MFCreateAttributes(&mut attributes, 2).map_err(win_err)?;
    let attributes = attributes
        .ok_or_else(|| CameraError::Io(std::io::Error::other("Failed to create attributes")))?;
    attributes
        .SetGUID(
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
        )
        .map_err(win_err)?;
    let id_hstring = HSTRING::from(sym_link);
    attributes
        .SetString(
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
            &id_hstring,
        )
        .map_err(win_err)?;
    MFCreateDeviceSource(&attributes).map_err(win_err)
}

struct NegotiatedFormat {
    width: u32,
    height: u32,
    fps: u32,
    format: PixelFormat,
    media_type: IMFMediaType,
}

unsafe fn parse_mf_frame_rate(mt: &IMFMediaType) -> Option<FrameRate> {
    let packed = mt.GetUINT64(&MF_MT_FRAME_RATE).ok()?;
    let num = ((packed >> 32) & 0xFFFF_FFFF) as u32;
    let den = (packed & 0xFFFF_FFFF) as u32;
    FrameRate::new(num, den)
}

fn negotiate_format(source: &IMFMediaSource, config: &CameraConfig) -> Result<NegotiatedFormat> {
    // SAFETY: `source` is an active Media Foundation `IMFMediaSource` owned by the caller.
    unsafe {
        let handler = find_first_video_stream_handler(source)?;
        let count = handler.GetMediaTypeCount().map_err(win_err)?;
        if count == 0 {
            return Err(CameraError::FormatNotSupported);
        }

        let mut media_types = Vec::with_capacity(count as usize);
        let mut candidates = Vec::with_capacity(count as usize);

        for index in 0..count {
            let Ok(mt) = handler.GetMediaTypeByIndex(index) else {
                continue;
            };
            if mt.GetGUID(&MF_MT_MAJOR_TYPE).ok() != Some(MFMediaType_Video) {
                continue;
            }
            let Ok(subtype) = mt.GetGUID(&MF_MT_SUBTYPE) else {
                continue;
            };
            let fmt = from_mf_guid(&subtype);
            let Ok(frame_size) = mt.GetUINT64(&MF_MT_FRAME_SIZE) else {
                continue;
            };
            let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
            let h = (frame_size & 0xFFFF_FFFF) as u32;
            if w == 0 || h == 0 {
                continue;
            }
            let fps_caps = match parse_mf_frame_rate(&mt) {
                Some(rate) => FpsCapability::Discrete(vec![rate]),
                None => FpsCapability::Unknown,
            };

            let cand_idx = media_types.len();
            media_types.push(mt);
            candidates.push(ModeCandidate {
                index: cand_idx,
                pixel_format: fmt,
                width: w,
                height: h,
                fps_caps,
            });
        }

        let winner = select_best_mode(&candidates, config, cfg!(feature = "turbojpeg"))?;
        let media_type = media_types.swap_remove(winner.index);
        Ok(NegotiatedFormat {
            width: winner.width,
            height: winner.height,
            fps: winner.target_fps,
            format: winner.pixel_format,
            media_type,
        })
    }
}

/// Parse an `IMFMediaType` into a [`MediaTypeSnapshot`], falling back to the provided
/// dimensions/pixel format when the corresponding MF attributes are absent.
unsafe fn parse_media_type_snapshot(
    mt: &IMFMediaType,
    fallback_w: u32,
    fallback_h: u32,
    fallback_fmt: PixelFormat,
    requested_pf: Option<PixelFormat>,
) -> MediaTypeSnapshot {
    // SAFETY: Caller guarantees `mt` is a valid `IMFMediaType` and Media Foundation is active.
    unsafe {
        let mut width = fallback_w;
        let mut height = fallback_h;
        if let Ok(frame_size) = mt.GetUINT64(&MF_MT_FRAME_SIZE) {
            let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
            let h = (frame_size & 0xFFFF_FFFF) as u32;
            if w > 0 && h > 0 {
                width = w;
                height = h;
            }
        }
        let mut pixel_format = fallback_fmt;
        if let Ok(subtype) = mt.GetGUID(&MF_MT_SUBTYPE) {
            let fmt = from_mf_guid(&subtype);
            if !matches!(fmt, PixelFormat::Other(_)) || requested_pf == Some(fmt) {
                pixel_format = fmt;
            }
        }
        let color_space = match mt.GetUINT32(&MF_MT_YUV_MATRIX) {
            Ok(1) => ColorSpace::Bt709,
            Ok(2) => ColorSpace::Bt601,
            Ok(4 | 5) => ColorSpace::Bt2020,
            _ => ColorSpace::Unknown,
        };
        let color_range = match mt.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE) {
            Ok(1) => ColorRange::Full,
            Ok(2) => ColorRange::Limited,
            _ => ColorRange::Unknown,
        };
        let (stride, _) =
            checked_calculate_buffer_size(width, height, pixel_format).unwrap_or((0, 0));
        let default_stride = query_default_stride(mt, width, stride);
        MediaTypeSnapshot {
            width,
            height,
            stride,
            default_stride,
            pixel_format,
            color_space,
            color_range,
        }
    }
}

/// Query the reader's active video media type and capture a [`MediaTypeSnapshot`] atomically
/// inside `OnReadSample` when `MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED` fires.
unsafe fn query_reader_media_type_snapshot(
    reader: &IMFSourceReader,
    requested_pf: Option<PixelFormat>,
) -> Option<MediaTypeSnapshot> {
    // SAFETY: Caller guarantees `reader` is a valid live `IMFSourceReader` and MF is active.
    unsafe {
        let mt = reader
            .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
            .ok()?;
        let frame_size = mt.GetUINT64(&MF_MT_FRAME_SIZE).ok()?;
        let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
        let h = (frame_size & 0xFFFF_FFFF) as u32;
        if w == 0 || h == 0 {
            return None;
        }
        let subtype = mt.GetGUID(&MF_MT_SUBTYPE).ok()?;
        let fmt = from_mf_guid(&subtype);
        Some(parse_media_type_snapshot(&mt, w, h, fmt, requested_pf))
    }
}

/// Query `MF_MT_DEFAULT_STRIDE` and fall back to `MFGetStrideForBitmapInfoHeader`
/// (when `MF_MT_SUBTYPE` is available) and `packed_stride`.
unsafe fn query_default_stride(mt: &IMFMediaType, width: u32, packed_stride: usize) -> i32 {
    // SAFETY: Caller guarantees `mt` is a valid `IMFMediaType` and MF is initialized.
    unsafe {
        let mt_default_stride = mt.GetUINT32(&MF_MT_DEFAULT_STRIDE).ok();
        let bmi_stride = mt
            .GetGUID(&MF_MT_SUBTYPE)
            .ok()
            .and_then(|subtype| MFGetStrideForBitmapInfoHeader(subtype.data1, width).ok());
        resolve_default_stride(mt_default_stride, bmi_stride, packed_stride)
    }
}
