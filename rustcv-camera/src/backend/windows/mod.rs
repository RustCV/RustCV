//! Windows Media Foundation (MSMF) camera backend — pure synchronous implementation.
//!
//! Uses `IMFSourceReader` with an `IMFSourceReaderCallback` bridged to blocking
//! `dequeue()` via `std::sync::{Mutex, Condvar}`.

#![allow(non_upper_case_globals)]

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};

use windows::core::{implement, Error as HResultError, IUnknown, Interface, GUID, HSTRING};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::*;

use crate::config::{CameraConfig, ResolvedConfig};
use crate::error::{CameraError, Result};
use crate::negotiate::{select_best_mode, FpsCapability, FrameRate, ModeCandidate};
use crate::pixel_format::PixelFormat;

use super::RawFrame;

// ─── Media Foundation global ref-counted lifecycle ──────────────────────────

static MF_INITIALIZED: AtomicBool = AtomicBool::new(false);
static MF_REFCNT: AtomicUsize = AtomicUsize::new(0);

fn win_err(e: HResultError) -> CameraError {
    CameraError::Io(std::io::Error::other(e.to_string()))
}

fn initialize_mf() -> Result<()> {
    if MF_INITIALIZED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
        .is_ok()
    {
        unsafe {
            // S_FALSE or RPC_E_CHANGED_MODE means COM is already initialized on this thread.
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            if hr.is_err() && hr.0 != 0x8001_0106u32 as i32 {
                MF_INITIALIZED.store(false, Ordering::Release);
                return Err(CameraError::Io(std::io::Error::other(format!(
                    "CoInitializeEx failed: {:?}",
                    hr
                ))));
            }

            if let Err(e) = MFStartup(MF_API_VERSION, MFSTARTUP_NOSOCKET) {
                CoUninitialize();
                MF_INITIALIZED.store(false, Ordering::Release);
                return Err(win_err(e));
            }
        }
    }
    MF_REFCNT.fetch_add(1, Ordering::Release);
    Ok(())
}

fn shutdown_mf() {
    if MF_REFCNT.fetch_sub(1, Ordering::SeqCst) == 1 && MF_INITIALIZED.load(Ordering::SeqCst) {
        unsafe {
            let _ = MFShutdown();
            CoUninitialize();
        }
        MF_INITIALIZED.store(false, Ordering::SeqCst);
    }
}

// ─── Pixel format GUID mapping ──────────────────────────────────────────────

fn from_mf_guid(guid: &GUID) -> PixelFormat {
    match *guid {
        MFVideoFormat_YUY2 => PixelFormat::Yuyv,
        MFVideoFormat_NV12 => PixelFormat::Nv12,
        MFVideoFormat_RGB24 => PixelFormat::Bgr24,
        MFVideoFormat_RGB32 => PixelFormat::Bgra32,
        MFVideoFormat_MJPG => PixelFormat::Mjpeg,
        _ => PixelFormat::Other(guid.data1),
    }
}

// ─── Thread-safe COM wrappers ───────────────────────────────────────────────

#[derive(Clone)]
struct SendableSample(IMFSample);
unsafe impl Send for SendableSample {}

#[derive(Clone)]
struct SendableSourceReader(IMFSourceReader);
unsafe impl Send for SendableSourceReader {}
unsafe impl Sync for SendableSourceReader {}

struct SlotState {
    sample: Option<SendableSample>,
    timestamp_100ns: i64,
    stopped: bool,
}

struct SharedState {
    slot: Mutex<SlotState>,
    cond: Condvar,
    is_running: AtomicBool,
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
        _dwstreamflags: u32,
        lltimestamp: i64,
        psample: windows_core::Ref<'_, IMFSample>,
    ) -> windows_core::Result<()> {
        if !self.shared.is_running.load(Ordering::Acquire) || hrstatus.is_err() {
            return Ok(());
        }

        if let Some(psample) = psample.as_ref() {
            if let Ok(mut guard) = self.shared.slot.lock() {
                guard.sample = Some(SendableSample(psample.clone()));
                guard.timestamp_100ns = lltimestamp;
                self.shared.cond.notify_one();
            }
        }

        if let Ok(reader_guard) = self.shared.reader.read() {
            if let Some(reader) = reader_guard.upgrade() {
                unsafe {
                    let _ = reader.0.ReadSample(
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                        0,
                        None,
                        None,
                        None,
                        None,
                    );
                }
            }
        }
        Ok(())
    }

    fn OnFlush(&self, _: u32) -> windows_core::Result<()> {
        Ok(())
    }

    fn OnEvent(&self, _: u32, _: windows_core::Ref<'_, IMFMediaEvent>) -> windows_core::Result<()> {
        Ok(())
    }
}

// ─── MsmfBackend ────────────────────────────────────────────────────────────

pub(crate) struct MsmfBackend {
    reader: Option<Arc<SendableSourceReader>>,
    shared: Option<Arc<SharedState>>,
    frame_buf: Vec<u8>,
    frame_len: usize,
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    sequence: u64,
    mf_acquired: bool,
}

unsafe impl Send for MsmfBackend {}

impl MsmfBackend {
    pub fn new() -> Self {
        Self {
            reader: None,
            shared: None,
            frame_buf: Vec::new(),
            frame_len: 0,
            width: 0,
            height: 0,
            stride: 0,
            pixel_format: PixelFormat::Yuyv,
            sequence: 0,
            mf_acquired: false,
        }
    }

    pub fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
        initialize_mf()?;
        self.mf_acquired = true;

        let index: usize = device.parse().unwrap_or(0);
        let symbolic_links = unsafe { enumerate_symbolic_links()? };
        let sym_link = symbolic_links.get(index).ok_or_else(|| {
            CameraError::DeviceNotFound(format!(
                "no camera at index {} (found {})",
                index,
                symbolic_links.len()
            ))
        })?;

        let media_source = unsafe { create_media_source(sym_link)? };
        let negotiated = negotiate_format(&media_source, config)?;

        let shared = Arc::new(SharedState {
            slot: Mutex::new(SlotState {
                sample: None,
                timestamp_100ns: 0,
                stopped: false,
            }),
            cond: Condvar::new(),
            is_running: AtomicBool::new(false),
            reader: RwLock::new(Weak::new()),
        });

        let mut actual_w = negotiated.width;
        let mut actual_h = negotiated.height;
        let mut actual_fps = negotiated.fps;
        let mut actual_fmt = negotiated.format;

        let callback: IMFSourceReaderCallback = MsmfCallback::new(shared.clone()).into();
        let source_reader = unsafe {
            let mut attr: Option<IMFAttributes> = None;
            MFCreateAttributes(&mut attr, 1).map_err(win_err)?;
            let attr = attr.ok_or_else(|| {
                CameraError::Io(std::io::Error::other("Failed to create IMFAttributes"))
            })?;
            attr.SetUnknown(
                &MF_SOURCE_READER_ASYNC_CALLBACK,
                &callback.cast::<IUnknown>().map_err(win_err)?,
            )
            .map_err(win_err)?;

            let reader =
                MFCreateSourceReaderFromMediaSource(&media_source, Some(&attr)).map_err(win_err)?;
            reader
                .SetCurrentMediaType(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    None,
                    &negotiated.media_type,
                )
                .map_err(win_err)?;

            // Read back the actual media type applied by Media Foundation.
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
                    if !matches!(fmt, PixelFormat::Other(_)) || config.pixel_format == Some(fmt) {
                        actual_fmt = fmt;
                    }
                }
                if let Some(rate) = parse_mf_frame_rate(&applied_mt) {
                    actual_fps = rate.rounded_fps();
                }
            }

            reader
        };

        let reader_arc = Arc::new(SendableSourceReader(source_reader));
        if let Ok(mut w) = shared.reader.write() {
            *w = Arc::downgrade(&reader_arc);
        }

        let (stride, total_size) = calculate_buffer_size(actual_w, actual_h, actual_fmt);

        self.reader = Some(reader_arc);
        self.shared = Some(shared);
        self.frame_buf = vec![0u8; total_size.max(1)];
        self.frame_len = 0;
        self.width = actual_w;
        self.height = actual_h;
        self.stride = stride;
        self.pixel_format = actual_fmt;
        self.sequence = 0;

        Ok(ResolvedConfig {
            width: actual_w,
            height: actual_h,
            fps: actual_fps,
            pixel_format: actual_fmt,
            buffer_count: 1,
        })
    }

    pub fn start(&mut self) -> Result<()> {
        let reader = self.reader.as_ref().ok_or(CameraError::StreamNotStarted)?;
        let shared = self.shared.as_ref().ok_or(CameraError::StreamNotStarted)?;

        if let Ok(mut guard) = shared.slot.lock() {
            guard.stopped = false;
        }
        shared.is_running.store(true, Ordering::Release);

        unsafe {
            reader
                .0
                .ReadSample(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    0,
                    None,
                    None,
                    None,
                    None,
                )
                .map_err(win_err)?;
        }
        Ok(())
    }

    pub fn stop(&mut self) -> Result<()> {
        if let Some(shared) = &self.shared {
            shared.is_running.store(false, Ordering::Release);
            if let Ok(mut guard) = shared.slot.lock() {
                guard.stopped = true;
                shared.cond.notify_all();
            }
        }
        if let Some(reader) = &self.reader {
            unsafe {
                let _ = reader.0.Flush(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32);
            }
        }
        Ok(())
    }

    pub fn dequeue(&mut self) -> Result<RawFrame<'_>> {
        let shared = self
            .shared
            .as_ref()
            .ok_or(CameraError::StreamNotStarted)?
            .clone();

        let (sample, ts_100ns) = {
            let mut guard = shared
                .slot
                .lock()
                .map_err(|_| CameraError::Io(std::io::Error::other("mutex poisoned")))?;
            while guard.sample.is_none() && !guard.stopped {
                guard = shared
                    .cond
                    .wait(guard)
                    .map_err(|_| CameraError::Io(std::io::Error::other("condvar poisoned")))?;
            }
            if guard.stopped && guard.sample.is_none() {
                return Err(CameraError::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "camera session stopped",
                )));
            }
            let sample = guard.sample.take().ok_or(CameraError::StreamNotStarted)?;
            (sample, guard.timestamp_100ns)
        };

        self.copy_sample(&sample.0)?;
        self.sequence += 1;

        Ok(RawFrame {
            index: 0,
            data: &self.frame_buf[..self.frame_len],
            width: self.width,
            height: self.height,
            stride: self.stride,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            timestamp_us: (ts_100ns.max(0) as u64) / 10,
        })
    }

    fn copy_sample(&mut self, sample: &IMFSample) -> Result<()> {
        unsafe {
            let buffer = sample.GetBufferByIndex(0).map_err(win_err)?;

            if self.pixel_format != PixelFormat::Mjpeg {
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
            std::ptr::copy_nonoverlapping(ptr, self.frame_buf.as_mut_ptr(), len);
            self.frame_len = len;
            let _ = buffer.Unlock();
            Ok(())
        }
    }

    unsafe fn copy_from_2d_buffer(&mut self, buffer: &IMF2DBuffer2) -> Result<()> {
        let (mut scanline0, mut pitch) = (std::ptr::null_mut(), 0i32);
        buffer.Lock2D(&mut scanline0, &mut pitch).map_err(win_err)?;

        let src_pitch = pitch.unsigned_abs() as usize;
        let row_bytes = self.stride;
        let h = self.height as usize;

        if self.pixel_format == PixelFormat::Nv12 {
            let uv_h = h.div_ceil(2);
            let total_h = h + uv_h;
            let src = if pitch < 0 {
                scanline0.sub((total_h - 1) * src_pitch)
            } else {
                scanline0
            };
            let needed = row_bytes * total_h;
            if self.frame_buf.len() < needed {
                self.frame_buf.resize(needed, 0);
            }
            for row in 0..h {
                std::ptr::copy_nonoverlapping(
                    src.add(row * src_pitch),
                    self.frame_buf.as_mut_ptr().add(row * row_bytes),
                    row_bytes,
                );
            }
            let y_size = row_bytes * h;
            let uv_src = src.add(h * src_pitch);
            for row in 0..uv_h {
                std::ptr::copy_nonoverlapping(
                    uv_src.add(row * src_pitch),
                    self.frame_buf.as_mut_ptr().add(y_size + row * row_bytes),
                    row_bytes,
                );
            }
            self.frame_len = needed;
        } else {
            let needed = row_bytes * h;
            if self.frame_buf.len() < needed {
                self.frame_buf.resize(needed, 0);
            }
            let src = if pitch < 0 {
                scanline0.sub((h - 1) * src_pitch)
            } else {
                scanline0
            };
            if src_pitch == row_bytes && pitch >= 0 {
                std::ptr::copy_nonoverlapping(src, self.frame_buf.as_mut_ptr(), needed);
            } else {
                for row in 0..h {
                    std::ptr::copy_nonoverlapping(
                        src.add(row * src_pitch),
                        self.frame_buf.as_mut_ptr().add(row * row_bytes),
                        row_bytes,
                    );
                }
            }
            self.frame_len = needed;
        }

        let _ = buffer.Unlock2D();
        Ok(())
    }
}

impl Drop for MsmfBackend {
    fn drop(&mut self) {
        let _ = self.stop();
        self.reader = None;
        self.shared = None;
        if self.mf_acquired {
            shutdown_mf();
            self.mf_acquired = false;
        }
    }
}

// ─── Device enumeration & format negotiation ────────────────────────────────

unsafe fn enumerate_symbolic_links() -> Result<Vec<String>> {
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
    let mut links = Vec::with_capacity(count as usize);
    for activate_opt in slice {
        if let Some(device) = activate_opt.take() {
            let link = get_attribute_string(
                &device,
                MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
            );
            if !link.is_empty() {
                links.push(link);
            }
        }
    }
    CoTaskMemFree(Some(pp_devices as *const _));
    links.sort();
    Ok(links)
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
        PixelFormat::Yuyv => (w * 2, w * 2 * h),
        PixelFormat::Bgr24 | PixelFormat::Rgb24 => (w * 3, w * 3 * h),
        PixelFormat::Bgra32 => (w * 4, w * 4 * h),
        PixelFormat::Mjpeg | PixelFormat::Other(_) => (0, w * h * 3),
    }
}
