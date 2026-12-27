//! Windows Media Foundation (MSMF) camera backend implementing [`CameraBackend`] and
//! [`CameraControls`].
//!
//! Hardened for production use with:
//! - Race-free `MFStartup`/`MFShutdown` reference counting + per-thread COM lifecycle guards
//!   (never invoking `CoUninitialize` on a different thread than `CoInitializeEx`),
//! - [`FrameSlot`] push-to-pull handoff with timeouts, [`CancelHandle`] wakeups, and
//!   `hrstatus.is_err()` USB disconnect signaling,
//! - Correct negative-pitch (`pitch < 0`) bottom-up scanline copy order in `copy_from_2d_buffer`,
//! - `E_ACCESSDENIED` → [`CameraError::PermissionDenied`] mapping,
//! - Stream-relative timestamp normalization to the host monotonic epoch, and
//! - Native UVC hardware controls via `IAMCameraControl` and `IAMVideoProcAmp`.

use std::cell::Cell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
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
use windows_core::{implement, Interface, GUID, HSTRING};

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::hal::{
    monotonic_now_us, CameraBackend, CameraControls, CameraMode, CancelHandle, ClockDomain,
    ColorRange, ColorSpace, DeviceInfo, FrameSlot, PermissionStatus, RawFrame,
};
use crate::negotiate::{select_best_mode, FpsCapability, FrameRate, ModeCandidate};
use crate::pixel_format::PixelFormat;

// ─── Process-safe Media Foundation & per-thread COM initialization ──────────

/// Serialized process-wide refcount protecting `MFStartup` / `MFShutdown` against races.
static MF_REFCOUNT: Mutex<usize> = Mutex::new(0);

thread_local! {
    /// Tracks whether the current thread initialized COM via `ensure_thread_com_initialized`
    /// so `CoInitializeEx` is balanced strictly on the same thread (never cross-thread).
    static THREAD_COM_INIT: Cell<bool> = const { Cell::new(false) };
}

/// Ensure COM is initialized on the calling thread without uninitializing on a different thread.
fn ensure_thread_com_initialized() -> Result<()> {
    THREAD_COM_INIT.with(|flag| {
        if flag.get() {
            return Ok(());
        }
        // SAFETY: Standard per-thread COM MTA initialization; `RPC_E_CHANGED_MODE` means
        // the thread already initialized COM (e.g., STA GUI thread) and needs no cleanup.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_ok() {
            flag.set(true);
            Ok(())
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(())
        } else {
            Err(win_err(windows_core::Error::from(hr)))
        }
    })
}

/// Scoped RAII guard for temporary COM initialization in free functions (`list_devices`).
struct ScopedCom {
    owned: bool,
}

impl ScopedCom {
    fn acquire() -> Result<Self> {
        let already = THREAD_COM_INIT.with(Cell::get);
        if already {
            return Ok(Self { owned: false });
        }
        // SAFETY: Balanced with `CoUninitialize` on the exact same thread in `Drop`.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_ok() {
            Ok(Self { owned: true })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self { owned: false })
        } else {
            Err(win_err(windows_core::Error::from(hr)))
        }
    }
}

impl Drop for ScopedCom {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: `ScopedCom` is `!Send` via usage strictly on the acquiring stack frame.
            unsafe { CoUninitialize() };
        }
    }
}

fn acquire_mf() -> Result<()> {
    ensure_thread_com_initialized()?;
    let mut guard = match MF_REFCOUNT.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if *guard == 0 {
        // SAFETY: `MFStartup` is serialized under `MF_REFCOUNT` after COM init.
        unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).map_err(win_err)? };
    }
    *guard += 1;
    Ok(())
}

fn release_mf() {
    let mut guard = match MF_REFCOUNT.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if *guard == 0 {
        return;
    }
    *guard -= 1;
    if *guard == 0 {
        // SAFETY: Serialized under `MF_REFCOUNT`; balances `MFStartup`.
        unsafe {
            let _ = MFShutdown();
        }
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
    let Ok(_com) = ScopedCom::acquire() else {
        return PermissionStatus::NotDetermined;
    };
    if acquire_mf().is_err() {
        return PermissionStatus::NotDetermined;
    }
    // SAFETY: Both COM and Media Foundation are active on this thread.
    let status = unsafe {
        match enumerate_device_entries() {
            Ok(entries) => {
                if let Some((_, sym_link)) = entries.first() {
                    match create_media_source(sym_link) {
                        Ok(source) => {
                            let _guard = SendableMediaSource(source);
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
    };
    release_mf();
    status
}

/// Enumerate all Media Foundation video capture devices with names, symbolic links, and modes.
pub(crate) fn list_devices() -> Result<Vec<DeviceInfo>> {
    let _com = ScopedCom::acquire()?;
    acquire_mf()?;
    // SAFETY: Both COM (`_com`) and Media Foundation (`acquire_mf`) are active on this thread.
    let res = unsafe { enumerate_device_infos() };
    release_mf();
    res
}

unsafe fn enumerate_device_infos() -> Result<Vec<DeviceInfo>> {
    let entries = enumerate_device_entries()?;
    let mut out = Vec::with_capacity(entries.len());

    for (idx, (name, sym_link)) in entries.into_iter().enumerate() {
        let supported_modes = match create_media_source(&sym_link) {
            Ok(source) => {
                let guard = SendableMediaSource(source);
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

unsafe fn enumerate_modes_for_source(source: &IMFMediaSource) -> Result<Vec<CameraMode>> {
    let pd = source.CreatePresentationDescriptor().map_err(win_err)?;
    let mut selected = false.into();
    let mut sd = None;
    pd.GetStreamDescriptorByIndex(0, &mut selected, &mut sd)
        .map_err(win_err)?;
    let sd = sd.ok_or_else(|| CameraError::Io(std::io::Error::other("no video stream")))?;
    let handler = sd.GetMediaTypeHandler().map_err(win_err)?;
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

struct SendableMediaSource(IMFMediaSource);
// SAFETY: `IMFMediaSource` is MTA-owned exclusively by `MsmfBackend`.
unsafe impl Send for SendableMediaSource {}

impl Drop for SendableMediaSource {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid `IMFMediaSource`; `Shutdown` releases kernel handles cleanly.
        unsafe {
            let _ = self.0.Shutdown();
        }
    }
}

struct SampleEnvelope {
    sample: SendableSample,
    sequence: u64,
    timestamp_100ns: i64,
    host_arrival_us: u64,
}

struct SharedState {
    slot: FrameSlot<SampleEnvelope>,
    is_running: AtomicBool,
    sequence: AtomicU64,
    media_type_changed: AtomicBool,
    flushed: (Mutex<bool>, Condvar),
    reader: RwLock<Weak<SendableSourceReader>>,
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
        if !self.shared.is_running.load(Ordering::Acquire) {
            return Ok(());
        }

        if hrstatus.is_err() {
            // Wake any blocked `dequeue()` immediately on USB disconnect or stream failure.
            self.shared.is_running.store(false, Ordering::Release);
            self.shared.slot.set_disconnected(format!(
                "MSMF OnReadSample failed (HRESULT 0x{:08x})",
                hrstatus.0 as u32
            ));
            return Ok(());
        }

        if (dwstreamflags & (MF_SOURCE_READERF_ERROR.0 as u32)) != 0 {
            self.shared.is_running.store(false, Ordering::Release);
            self.shared
                .slot
                .set_disconnected("MSMF stream reported MF_SOURCE_READERF_ERROR");
            return Ok(());
        }

        if (dwstreamflags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
            self.shared.is_running.store(false, Ordering::Release);
            self.shared
                .slot
                .set_disconnected("MSMF stream ended unexpectedly (ENDOFSTREAM)");
            return Ok(());
        }

        if (dwstreamflags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32)) != 0 {
            self.shared
                .media_type_changed
                .store(true, Ordering::Release);
        }

        if let Some(psample) = psample.as_ref() {
            let arrival = monotonic_now_us();
            let seq = self.shared.sequence.fetch_add(1, Ordering::Relaxed) + 1;
            let _ = self.shared.slot.push_latest(SampleEnvelope {
                sample: SendableSample(psample.clone()),
                sequence: seq,
                timestamp_100ns: lltimestamp,
                host_arrival_us: arrival,
            });
        }

        if let Ok(reader_guard) = self.shared.reader.read() {
            if let Some(reader) = reader_guard.upgrade() {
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
                    self.shared.is_running.store(false, Ordering::Release);
                    self.shared
                        .slot
                        .set_disconnected(format!("MSMF ReadSample re-issue failed: {err}"));
                }
            }
        }
        Ok(())
    }

    fn OnFlush(&self, _: u32) -> windows_core::Result<()> {
        let (lock, cvar) = &self.shared.flushed;
        let mut done = match lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *done = true;
        cvar.notify_all();
        Ok(())
    }

    fn OnEvent(&self, _: u32, _: windows_core::Ref<'_, IMFMediaEvent>) -> windows_core::Result<()> {
        Ok(())
    }
}

// ─── MsmfBackend ────────────────────────────────────────────────────────────

/// Windows Media Foundation (MSMF) synchronous camera capture backend.
pub struct MsmfBackend {
    media_source: Option<SendableMediaSource>,
    reader: Option<Arc<SendableSourceReader>>,
    shared: Option<Arc<SharedState>>,
    cancel: CancelHandle,
    timeout: Option<Duration>,
    frame_buf: Vec<u8>,
    frame_len: usize,
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    color_space: ColorSpace,
    color_range: ColorRange,
    sequence: u64,
    /// Epoch anchor `(first_stream_us, first_host_us)` for monotonic timestamp normalization.
    ts_anchor: Option<(u64, u64)>,
    mf_acquired: bool,
}

// SAFETY: All COM interfaces are MTA-safe and exclusively owned by `MsmfBackend`.
unsafe impl Send for MsmfBackend {}

impl Default for MsmfBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MsmfBackend {
    /// Create a new uninitialized Windows MSMF backend.
    pub fn new() -> Self {
        Self {
            media_source: None,
            reader: None,
            shared: None,
            cancel: CancelHandle::new(),
            timeout: None,
            frame_buf: Vec::new(),
            frame_len: 0,
            width: 0,
            height: 0,
            stride: 0,
            pixel_format: PixelFormat::Yuyv,
            color_space: ColorSpace::Unknown,
            color_range: ColorRange::Unknown,
            sequence: 0,
            ts_anchor: None,
            mf_acquired: false,
        }
    }

    fn release_current(&mut self) {
        let _ = self.stop();
        self.reader = None;
        self.media_source = None;
        self.shared = None;
        self.ts_anchor = None;
    }

    fn copy_sample(&mut self, sample: &IMFSample) -> Result<()> {
        // SAFETY: `sample` is a valid COM `IMFSample` returned by Media Foundation.
        unsafe {
            let buffer = sample.GetBufferByIndex(0).map_err(win_err)?;

            if self.stride > 0
                && !matches!(
                    self.pixel_format,
                    PixelFormat::Mjpeg | PixelFormat::Other(_)
                )
            {
                if let Ok(buffer2d) = buffer.cast::<IMF2DBuffer2>() {
                    return self.copy_from_2d_buffer(&buffer2d);
                }
            }

            let (mut ptr, mut len) = (std::ptr::null_mut(), 0u32);
            buffer
                .Lock(&mut ptr, None, Some(&mut len))
                .map_err(win_err)?;
            let len = len as usize;
            if self.frame_buf.len() < len {
                self.frame_buf.resize(len, 0);
            }
            if len > 0 && !ptr.is_null() {
                std::ptr::copy_nonoverlapping(ptr, self.frame_buf.as_mut_ptr(), len);
            }
            self.frame_len = len;
            let _ = buffer.Unlock();
            Ok(())
        }
    }

    /// Copy from an `IMF2DBuffer2` while enforcing locked buffer bounds and respecting both
    /// positive (top-down) and negative (bottom-up) `pitch`.
    ///
    /// In Media Foundation `Lock2DSize`, `scanline0` points to top row 0 and every row `r`
    /// resides at `scanline0 + r * pitch`. Every source row span is checked against
    /// `[buf_start, buf_start + buf_len)` before copying.
    unsafe fn copy_from_2d_buffer(&mut self, buffer: &IMF2DBuffer2) -> Result<()> {
        let (mut scanline0, mut pitch, mut buf_start, mut buf_len) =
            (std::ptr::null_mut(), 0i32, std::ptr::null_mut(), 0u32);
        buffer
            .Lock2DSize(
                MF2DBuffer_LockFlags_Read,
                &mut scanline0,
                &mut pitch,
                &mut buf_start,
                &mut buf_len,
            )
            .map_err(win_err)?;

        let copy_result = (|| -> Result<()> {
            if scanline0.is_null() || buf_start.is_null() || buf_len == 0 {
                return Err(CameraError::DecodeError(
                    "MSMF 2D buffer returned null pointer or empty buffer".to_string(),
                ));
            }
            let src_pitch = pitch.unsigned_abs() as usize;
            if self.stride == 0 || src_pitch < self.stride {
                return Err(CameraError::DecodeError(format!(
                    "MSMF 2D buffer pitch ({src_pitch}) smaller than expected stride ({})",
                    self.stride
                )));
            }
            let row_bytes = self.stride;
            let h = self.height as usize;
            let base_addr = buf_start as usize;
            let end_addr = base_addr.checked_add(buf_len as usize).ok_or_else(|| {
                CameraError::DecodeError("MSMF 2D buffer end address overflow".to_string())
            })?;
            let scan0_addr = scanline0 as usize;

            let checked_src_row = |row_idx: usize| -> Result<*const u8> {
                let offset = row_idx.checked_mul(src_pitch).ok_or_else(|| {
                    CameraError::DecodeError("MSMF 2D buffer row offset overflow".to_string())
                })?;
                let row_addr = if pitch >= 0 {
                    scan0_addr.checked_add(offset)
                } else {
                    scan0_addr.checked_sub(offset)
                }
                .ok_or_else(|| {
                    CameraError::DecodeError("MSMF 2D buffer row address overflow".to_string())
                })?;
                let row_end = row_addr.checked_add(row_bytes).ok_or_else(|| {
                    CameraError::DecodeError("MSMF 2D buffer row end overflow".to_string())
                })?;
                if row_addr < base_addr || row_end > end_addr {
                    return Err(CameraError::DecodeError(format!(
                        "MSMF 2D buffer row {row_idx} out of bounds (buf_len={buf_len})"
                    )));
                }
                Ok(row_addr as *const u8)
            };

            if matches!(self.pixel_format, PixelFormat::Nv12 | PixelFormat::P010) {
                let uv_h = h.div_ceil(2);
                let total_h = h + uv_h;
                let needed = self.stride.checked_mul(total_h).ok_or_else(|| {
                    CameraError::DecodeError("MSMF planar buffer size overflow".to_string())
                })?;
                if self.frame_buf.len() < needed {
                    self.frame_buf.resize(needed, 0);
                }
                for row in 0..h {
                    let src_row = checked_src_row(row)?;
                    std::ptr::copy_nonoverlapping(
                        src_row,
                        self.frame_buf.as_mut_ptr().add(row * self.stride),
                        row_bytes,
                    );
                }
                let y_size = self.stride * h;
                for row in 0..uv_h {
                    let src_row = checked_src_row(h + row)?;
                    std::ptr::copy_nonoverlapping(
                        src_row,
                        self.frame_buf.as_mut_ptr().add(y_size + row * self.stride),
                        row_bytes,
                    );
                }
                self.frame_len = needed;
            } else {
                let needed = self.stride.checked_mul(h).ok_or_else(|| {
                    CameraError::DecodeError("MSMF packed buffer size overflow".to_string())
                })?;
                if self.frame_buf.len() < needed {
                    self.frame_buf.resize(needed, 0);
                }
                for row in 0..h {
                    let src_row = checked_src_row(row)?;
                    std::ptr::copy_nonoverlapping(
                        src_row,
                        self.frame_buf.as_mut_ptr().add(row * self.stride),
                        row_bytes,
                    );
                }
                self.frame_len = needed;
            }
            Ok(())
        })();

        let _ = buffer.Unlock2D();
        copy_result
    }

    /// Refresh active dimensions/stride/format when MSMF signals `CURRENTMEDIATYPECHANGED`.
    fn refresh_current_media_type(&mut self) {
        let Some(reader) = &self.reader else {
            return;
        };
        // SAFETY: `reader.0` is a valid live `IMFSourceReader`.
        let Ok(mt) = (unsafe {
            reader
                .0
                .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
        }) else {
            return;
        };
        // SAFETY: `mt` is a valid `IMFMediaType`.
        unsafe {
            if let Ok(frame_size) = mt.GetUINT64(&MF_MT_FRAME_SIZE) {
                let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
                let h = (frame_size & 0xFFFF_FFFF) as u32;
                if w > 0 && h > 0 {
                    self.width = w;
                    self.height = h;
                }
            }
            if let Ok(subtype) = mt.GetGUID(&MF_MT_SUBTYPE) {
                let fmt = from_mf_guid(&subtype);
                if !matches!(fmt, PixelFormat::Other(_)) {
                    self.pixel_format = fmt;
                }
            }
            if let Ok(matrix) = mt.GetUINT32(&MF_MT_YUV_MATRIX) {
                self.color_space = match matrix {
                    1 => ColorSpace::Bt709,
                    2 => ColorSpace::Bt601,
                    4 | 5 => ColorSpace::Bt2020,
                    _ => ColorSpace::Unknown,
                };
            }
            if let Ok(nom_range) = mt.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE) {
                self.color_range = match nom_range {
                    1 => ColorRange::Full,
                    2 => ColorRange::Limited,
                    _ => ColorRange::Unknown,
                };
            }
            let (stride, total_size) =
                calculate_buffer_size(self.width, self.height, self.pixel_format);
            self.stride = stride;
            if self.frame_buf.len() < total_size {
                self.frame_buf.resize(total_size, 0);
            }
        }
    }
}

impl CameraBackend for MsmfBackend {
    fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        self.release_current();
        self.cancel.reset();
        self.timeout = config.timeout_duration();

        if !self.mf_acquired {
            acquire_mf()?;
            self.mf_acquired = true;
        } else {
            ensure_thread_com_initialized()?;
        }

        // SAFETY: Media Foundation and COM are initialized on this thread.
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
        let media_source = SendableMediaSource(unsafe { create_media_source(&sym_link)? });
        let negotiated = negotiate_format(&media_source.0, config)?;

        let shared = Arc::new(SharedState {
            slot: FrameSlot::with_cancel_handle(self.cancel.clone()),
            is_running: AtomicBool::new(false),
            sequence: AtomicU64::new(0),
            media_type_changed: AtomicBool::new(false),
            flushed: (Mutex::new(false), Condvar::new()),
            reader: RwLock::new(Weak::new()),
        });

        let mut actual_w = negotiated.width;
        let mut actual_h = negotiated.height;
        let mut actual_fps = negotiated.fps;
        let mut actual_fmt = negotiated.format;
        let mut color_space = ColorSpace::Unknown;
        let mut color_range = ColorRange::Unknown;

        let callback: IMFSourceReaderCallback = MsmfCallback::new(shared.clone()).into();
        // SAFETY: All COM interfaces are valid and owned until dropped.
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
                if let Ok(frame_size) = applied_mt.GetUINT64(&MF_MT_FRAME_SIZE) {
                    let w = ((frame_size >> 32) & 0xFFFF_FFFF) as u32;
                    let h = (frame_size & 0xFFFF_FFFF) as u32;
                    if w > 0 && h > 0 {
                        actual_w = w;
                        actual_h = h;
                    }
                }
                if let Ok(subtype) = applied_mt.GetGUID(&MF_MT_SUBTYPE) {
                    let fmt = from_mf_guid(&subtype);
                    if !matches!(fmt, PixelFormat::Other(_))
                        || config.requested_pixel_format() == Some(fmt)
                    {
                        actual_fmt = fmt;
                    }
                }
                if let Some(rate) = parse_mf_frame_rate(&applied_mt) {
                    actual_fps = rate.rounded_fps();
                }
                if let Ok(matrix) = applied_mt.GetUINT32(&MF_MT_YUV_MATRIX) {
                    color_space = match matrix {
                        1 => ColorSpace::Bt709,
                        2 => ColorSpace::Bt601,
                        4 | 5 => ColorSpace::Bt2020,
                        _ => ColorSpace::Unknown,
                    };
                }
                if let Ok(nom_range) = applied_mt.GetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE) {
                    color_range = match nom_range {
                        1 => ColorRange::Full,
                        2 => ColorRange::Limited,
                        _ => ColorRange::Unknown,
                    };
                }
            }

            reader
        };

        let reader_arc = Arc::new(SendableSourceReader(source_reader));
        if let Ok(mut w) = shared.reader.write() {
            *w = Arc::downgrade(&reader_arc);
        }

        let (stride, total_size) = calculate_buffer_size(actual_w, actual_h, actual_fmt);

        self.media_source = Some(media_source);
        self.reader = Some(reader_arc);
        self.shared = Some(shared);
        self.frame_buf = vec![0u8; total_size.max(1)];
        self.frame_len = 0;
        self.width = actual_w;
        self.height = actual_h;
        self.stride = stride;
        self.pixel_format = actual_fmt;
        self.color_space = color_space;
        self.color_range = color_range;
        self.sequence = 0;
        self.ts_anchor = None;

        Ok(ResolvedConfig {
            width: actual_w,
            height: actual_h,
            fps: actual_fps,
            pixel_format: actual_fmt,
            buffer_count: 1,
        })
    }

    fn start(&mut self) -> Result<()> {
        let reader = self.reader.as_ref().ok_or(CameraError::StreamNotStarted)?;
        let shared = self.shared.as_ref().ok_or(CameraError::StreamNotStarted)?;

        self.ts_anchor = None;
        shared.slot.reset();
        shared.is_running.store(true, Ordering::Release);

        // SAFETY: `reader` is valid and async callback is attached.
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
            shared.is_running.store(false, Ordering::Release);
            return Err(win_err(err));
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if let Some(shared) = &self.shared {
            shared.is_running.store(false, Ordering::Release);
            shared.slot.close();
            let (lock, _) = &shared.flushed;
            let mut done = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *done = false;
        }
        if let Some(reader) = &self.reader {
            // SAFETY: Flushing cancels pending async ReadSample callbacks cleanly.
            let flush_res = unsafe { reader.0.Flush(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32) };
            if flush_res.is_ok() {
                if let Some(shared) = &self.shared {
                    let (lock, cvar) = &shared.flushed;
                    let guard = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    let _ =
                        cvar.wait_timeout_while(guard, Duration::from_millis(500), |done| !*done);
                }
            }
        }
        Ok(())
    }

    fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        let shared = self
            .shared
            .as_ref()
            .ok_or(CameraError::StreamNotStarted)?
            .clone();

        let env = shared.slot.take_timeout(self.timeout)?;
        if shared.media_type_changed.swap(false, Ordering::AcqRel) {
            self.refresh_current_media_type();
        }
        self.copy_sample(&env.sample.0)?;
        self.sequence = env.sequence;

        let raw_stream_us = (env.timestamp_100ns.max(0) as u64) / 10;
        let (anchor_stream, anchor_host) = *self
            .ts_anchor
            .get_or_insert((raw_stream_us, env.host_arrival_us));
        let normalized_sensor_us =
            anchor_host.saturating_add(raw_stream_us.saturating_sub(anchor_stream));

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
            clock_domain: ClockDomain::StreamRelative,
            color_space: self.color_space,
            color_range: self.color_range,
            metadata: None,
        })
    }

    fn cancel_handle(&self) -> Option<CancelHandle> {
        Some(self.cancel.clone())
    }

    fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        if self.media_source.is_some() {
            Some(self)
        } else {
            None
        }
    }
}

impl MsmfBackend {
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
}

impl CameraControls for MsmfBackend {
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        let ctrl = self.cam_control()?;
        let (mut cur, mut _flags) = (0i32, 0i32);
        // SAFETY: Valid COM interface queried from `IMFMediaSource`.
        unsafe {
            let _ = ctrl.Get(CameraControl_Exposure.0, &mut cur, &mut _flags);
            let flags = if enabled {
                CameraControl_Flags_Auto.0
            } else {
                CameraControl_Flags_Manual.0
            };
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
            let (mut lo, mut hi, mut _step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
            let clamped = if ctrl
                .GetRange(
                    CameraControl_Exposure.0,
                    &mut lo,
                    &mut hi,
                    &mut _step,
                    &mut _def,
                    &mut _caps,
                )
                .is_ok()
            {
                log2_val.clamp(lo, hi)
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
        let (mut lo, mut hi, mut _step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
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
            let span = i64::from(hi) - i64::from(lo);
            let raw = (i64::from(lo)
                + (span as f64 * f64::from(gain.clamp(0.0, 1.0))).round() as i64)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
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
        let (mut cur, mut _flags) = (0, 0);
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; out-pointers are stack locals.
        unsafe {
            let _ = ctrl.Get(CameraControl_Focus.0, &mut cur, &mut _flags);
            let flags = if enabled {
                CameraControl_Flags_Auto.0
            } else {
                CameraControl_Flags_Manual.0
            };
            ctrl.Set(CameraControl_Focus.0, cur, flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_focus: {e}")))
        }
    }

    fn set_focus(&mut self, focus: f32) -> Result<()> {
        let ctrl = self.cam_control()?;
        let (mut lo, mut hi, mut _step, mut _def, mut _caps) = (0, 0, 0, 0, 0);
        // SAFETY: `ctrl` is a valid `IAMCameraControl` COM interface; all out-pointers are stack locals.
        unsafe {
            ctrl.GetRange(
                CameraControl_Focus.0,
                &mut lo,
                &mut hi,
                &mut _step,
                &mut _def,
                &mut _caps,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("focus: {e}")))?;
            let span = i64::from(hi) - i64::from(lo);
            let raw = (i64::from(lo)
                + (span as f64 * f64::from(focus.clamp(0.0, 1.0))).round() as i64)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            ctrl.Set(CameraControl_Focus.0, raw, CameraControl_Flags_Manual.0)
                .map_err(|e| CameraError::ControlNotSupported(format!("focus: {e}")))
        }
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        let amp = self.video_proc_amp()?;
        let (mut cur, mut _flags) = (0, 0);
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface; out-pointers are stack locals.
        unsafe {
            let _ = amp.Get(VideoProcAmp_WhiteBalance.0, &mut cur, &mut _flags);
            let flags = if enabled {
                VideoProcAmp_Flags_Auto.0
            } else {
                VideoProcAmp_Flags_Manual.0
            };
            amp.Set(VideoProcAmp_WhiteBalance.0, cur, flags)
                .map_err(|e| CameraError::ControlNotSupported(format!("auto_white_balance: {e}")))
        }
    }

    fn set_white_balance_kelvin(&mut self, kelvin: u32) -> Result<()> {
        let amp = self.video_proc_amp()?;
        // SAFETY: `amp` is a valid `IAMVideoProcAmp` COM interface.
        unsafe {
            amp.Set(
                VideoProcAmp_WhiteBalance.0,
                kelvin.min(i32::MAX as u32) as i32,
                VideoProcAmp_Flags_Manual.0,
            )
            .map_err(|e| CameraError::ControlNotSupported(format!("white_balance_kelvin: {e}")))
        }
    }
}

impl Drop for MsmfBackend {
    fn drop(&mut self) {
        self.release_current();
        if self.mf_acquired {
            release_mf();
            self.mf_acquired = false;
        }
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

unsafe fn get_attribute_string(attr: &IMFActivate, guid: GUID) -> String {
    let mut value = MaybeUninit::uninit();
    let mut length = MaybeUninit::uninit();
    if attr
        .GetAllocatedString(&guid, value.as_mut_ptr(), length.as_mut_ptr())
        .is_err()
    {
        return String::new();
    }
    let value = value.assume_init();
    let length = length.assume_init();
    let slice = std::slice::from_raw_parts(value.as_ptr(), length as usize);
    let s = String::from_utf16_lossy(slice);
    CoTaskMemFree(Some(value.as_ptr() as *const _));
    s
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
        let pd = source.CreatePresentationDescriptor().map_err(win_err)?;
        let mut selected = false.into();
        let mut sd = None;
        pd.GetStreamDescriptorByIndex(0, &mut selected, &mut sd)
            .map_err(win_err)?;
        let sd =
            sd.ok_or_else(|| CameraError::Io(std::io::Error::other("No video stream found")))?;
        let handler = sd.GetMediaTypeHandler().map_err(win_err)?;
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

fn calculate_buffer_size(width: u32, height: u32, format: PixelFormat) -> (usize, usize) {
    let w = width as usize;
    let h = height as usize;
    match format {
        PixelFormat::Nv12 => (w, w * h + w * h.div_ceil(2)),
        PixelFormat::Yuyv | PixelFormat::Y16 => (w * 2, w * 2 * h),
        PixelFormat::P010 => (w * 2, w * 2 * h + w * 2 * h.div_ceil(2)),
        PixelFormat::Bgr24 | PixelFormat::Rgb24 => (w * 3, w * 3 * h),
        PixelFormat::Bgra32 => (w * 4, w * 4 * h),
        PixelFormat::Mjpeg | PixelFormat::Other(_) => (0, w * h * 3),
    }
}
