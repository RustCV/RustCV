//! Pure-Rust userspace USB Video Class (UVC 1.1/1.5) camera backend.
//!
//! - [`self::descriptor`] and [`self::payload`] are 100% pure Rust and compiled under
//!   `#[cfg(any(feature = "uvc", test))]` so unit tests, fuzzers, and Miri always verify them.
//! - `UvcBackend` is compiled under `#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]`
//!   and drives USB VideoControl / VideoStreaming endpoints through `nusb`.

pub mod descriptor;
pub mod payload;

#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
mod controls;

#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
mod imp {
    use std::io;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread::{self, JoinHandle, Thread};
    use std::time::{Duration, Instant};

    use nusb::transfer::{Control, ControlType, Recipient, RequestBuffer, TransferError};
    use nusb::{Device, Interface};

    use super::controls::UvcControls;
    use super::descriptor::{
        fps_to_interval_100ns, parse_uvc_descriptors, ProbeCommitControl, UvcDeviceDescriptors,
        UvcEndpointTransferType, UvcStreamingEndpoint, USB_CLASS_VIDEO,
    };
    use super::payload::{AssembledUvcFrame, UvcPayloadAssembler};
    use crate::config::{CameraConfig, FrameDecodeLimits, ResolvedConfig};
    use crate::error::{CameraError, Result};
    use crate::hal::{
        monotonic_now_us, CameraBackend, CameraControls, CancelHandle, ClockDomain, ColorRange,
        ColorSpace, DeviceInfo, FrameSlot, RawFrame,
    };
    use crate::negotiate::select_best_mode;
    use crate::pixel_format::PixelFormat;

    /// UVC VideoStreaming Probe control selector (`VS_PROBE_CONTROL`).
    const VS_PROBE_CONTROL: u8 = 0x01;
    /// UVC VideoStreaming Commit control selector (`VS_COMMIT_CONTROL`).
    const VS_COMMIT_CONTROL: u8 = 0x02;
    /// UVC class-specific control request: `SET_CUR`.
    const UVC_SET_CUR: u8 = 0x01;
    /// UVC class-specific control request: `GET_CUR`.
    const UVC_GET_CUR: u8 = 0x81;

    /// Timeout for Probe/Commit control transfers.
    const PROBE_COMMIT_TIMEOUT: Duration = Duration::from_secs(1);

    /// Number of concurrent USB bulk IN transfers kept in flight on the capture thread.
    const INFLIGHT_TRANSFERS: usize = 4;

    /// Default bulk transfer chunk size when the device reports zero `dwMaxPayloadTransferSize`.
    const DEFAULT_BULK_CHUNK_BYTES: usize = 16 * 1024;

    /// Upper bound for a single USB bulk transfer buffer.
    const MAX_BULK_CHUNK_BYTES: usize = 256 * 1024;

    /// Bounded timeout for draining cancelled USB bulk-IN URBs during stop or recovery.
    const BULK_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);

    /// Consecutive `TransferError::Fault | Unknown` count before marking the device disconnected.
    const MAX_CONSECUTIVE_BULK_FAULTS: u8 = 3;

    /// Escalating recovery decision for repeated USB bulk transfer faults.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum BulkFaultAction {
        /// Cancel pending URBs, drain, reset assembler, and resubmit.
        DrainAndResubmit,
        /// Cancel pending URBs, drain, issue `CLEAR_FEATURE(ENDPOINT_HALT)`, reset, and resubmit.
        ClearHaltAndResubmit,
        /// Too many consecutive faults; report disconnect to the consumer.
        Disconnect,
    }

    /// Returns `true` if `VS_COMMIT SET_CUR` must be re-sent after `clear_halt()` to restart a
    /// bulk UVC stream (`alt_setting == 0`, where `CLEAR_FEATURE(ENDPOINT_HALT)` stops streaming).
    #[inline]
    const fn should_recommit_after_clear_halt(alt_setting: u8) -> bool {
        alt_setting == 0
    }

    /// Clear a halted bulk endpoint and, for bulk UVC endpoints (`alt_setting == 0`), immediately
    /// re-send `VS_COMMIT SET_CUR` so the camera resumes transmitting frames.
    fn restart_bulk_endpoint(
        queue: &mut nusb::transfer::Queue<RequestBuffer>,
        vs_interface: &Interface,
        vs_iface_num: u8,
        commit_bytes: &[u8],
        recommit: bool,
        stop_flag: &AtomicBool,
    ) -> bool {
        if queue.clear_halt().is_err() {
            return false;
        }
        if stop_flag.load(Ordering::Acquire) {
            return true;
        }
        if recommit && send_vs_commit(vs_interface, vs_iface_num, commit_bytes).is_err() {
            return false;
        }
        true
    }

    /// Pure-Rust state tracker for bounded recovery from transient USB bulk transfer faults.
    #[derive(Debug, Default)]
    struct BulkFaultTracker {
        consecutive_faults: u8,
    }

    impl BulkFaultTracker {
        fn on_success(&mut self) {
            self.consecutive_faults = 0;
        }

        fn on_fault(&mut self) -> BulkFaultAction {
            self.consecutive_faults = self.consecutive_faults.saturating_add(1);
            if self.consecutive_faults >= MAX_CONSECUTIVE_BULK_FAULTS {
                BulkFaultAction::Disconnect
            } else if self.consecutive_faults == 1 {
                BulkFaultAction::DrainAndResubmit
            } else {
                BulkFaultAction::ClearHaltAndResubmit
            }
        }
    }

    /// Result of draining cancelled USB bulk-IN URBs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct DrainOutcome {
        /// True if all pending URBs completed (`queue.pending() == 0`).
        drained: bool,
        /// True if any drained completion reported `TransferError::Disconnected`.
        disconnected: bool,
    }

    /// Cancel all pending bulk-IN transfers and wait up to `timeout` for them to drain.
    fn drain_cancelled_queue(
        queue: &mut nusb::transfer::Queue<RequestBuffer>,
        cx: &mut Context<'_>,
        timeout: Duration,
    ) -> DrainOutcome {
        queue.cancel_all();
        let start = Instant::now();
        let mut disconnected = false;
        while queue.pending() > 0 {
            if start.elapsed() >= timeout {
                return DrainOutcome {
                    drained: false,
                    disconnected,
                };
            }
            match queue.poll_next(cx) {
                Poll::Ready(completion) => {
                    if matches!(completion.status, Err(TransferError::Disconnected)) {
                        disconnected = true;
                    }
                }
                Poll::Pending => {
                    thread::park_timeout(Duration::from_millis(5));
                }
            }
        }
        DrainOutcome {
            drained: true,
            disconnected,
        }
    }

    /// Zero-dependency [`Wake`] implementation backed by [`Thread::unpark`].
    struct ThreadWaker(Thread);

    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    struct UvcFrameItem {
        data: Vec<u8>,
        sequence: u64,
        sensor_timestamp_us: u64,
        host_arrival_timestamp_us: u64,
        clock_domain: ClockDomain,
    }

    struct ActiveStream {
        stop_flag: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        vs_interface: Interface,
        reset_alt_setting: bool,
    }

    struct OpenedDevice {
        _device: Device,
        _vc_interface: Interface,
        vs_interface: Interface,
        descriptors: UvcDeviceDescriptors,
        vs_iface_num: u8,
        preferred_endpoint: Option<u8>,
        clock_frequency_hz: u32,
        resolved: ResolvedConfig,
        max_payload_transfer_size: usize,
        raw_max_payload_transfer_size: Option<usize>,
        commit_bytes: Vec<u8>,
        decode_limits: FrameDecodeLimits,
        timeout: Option<Duration>,
    }

    /// Pure-Rust userspace USB Video Class (UVC 1.1/1.5) camera backend powered by `nusb`.
    ///
    /// Implements [`CameraBackend`] with unified cross-platform mode negotiation,
    /// UVC Probe/Commit control transfers, [`FrameSlot`] Always-Latest delivery, [`CancelHandle`]
    /// cancellation, per-frame timeouts, and [`CameraControls`] over UVC Camera Terminal and
    /// Processing Unit requests.
    pub struct UvcBackend {
        slot: FrameSlot<UvcFrameItem>,
        opened: Option<OpenedDevice>,
        controls: Option<UvcControls>,
        stream: Option<ActiveStream>,
        current_frame: Option<UvcFrameItem>,
    }

    impl std::fmt::Debug for UvcBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("UvcBackend")
                .field("opened", &self.opened.is_some())
                .field("streaming", &self.stream.is_some())
                .finish_non_exhaustive()
        }
    }

    impl Default for UvcBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl UvcBackend {
        /// Create a new unopened [`UvcBackend`] with its own persistent [`CancelHandle`].
        pub fn new() -> Self {
            Self {
                slot: FrameSlot::new(),
                opened: None,
                controls: None,
                stream: None,
                current_frame: None,
            }
        }

        /// Enumerate all USB Video Class (UVC) cameras currently attached to the host.
        pub fn list_devices() -> Result<Vec<DeviceInfo>> {
            let usb_devices = nusb::list_devices().map_err(|e| {
                CameraError::Io(io::Error::other(format!("nusb list_devices: {e}")))
            })?;

            let mut results = Vec::new();
            for dev in usb_devices {
                if !is_uvc_device(&dev) {
                    continue;
                }
                let index = results.len() as u32;
                let id = format_uvc_device_id(&dev);
                let name = format_uvc_device_name(&dev);
                let bus_info = Some(format!(
                    "usb-bus{}-addr{}",
                    dev.bus_number(),
                    dev.device_address()
                ));

                // Best-effort descriptor inspection: opening may fail if the OS driver holds
                // exclusive access, so fall back to an empty mode list cleanly.
                let supported_modes = dev
                    .open()
                    .ok()
                    .and_then(|handle| {
                        let cfg = handle.active_configuration().ok()?;
                        let desc = parse_uvc_descriptors(cfg.descriptors().as_bytes()).ok()?;
                        Some(desc.camera_modes())
                    })
                    .unwrap_or_default();

                results.push(DeviceInfo {
                    index,
                    name,
                    id,
                    bus_info,
                    supported_modes,
                });
            }
            Ok(results)
        }
    }

    impl Drop for UvcBackend {
        fn drop(&mut self) {
            let _ = self.stop();
        }
    }

    /// Check whether a USB device advertises USB Video Class (`0x0E`).
    fn is_uvc_device(dev: &nusb::DeviceInfo) -> bool {
        dev.class() == USB_CLASS_VIDEO
            || dev
                .interfaces()
                .any(|iface| iface.class() == USB_CLASS_VIDEO)
    }

    /// Format a stable userspace UVC device identifier (`uvc:<vid>:<pid>:<bus>:<addr>`).
    fn format_uvc_device_id(dev: &nusb::DeviceInfo) -> String {
        format!(
            "uvc:{:04x}:{:04x}:{}:{}",
            dev.vendor_id(),
            dev.product_id(),
            dev.bus_number(),
            dev.device_address()
        )
    }

    /// Format a human-readable UVC device name.
    fn format_uvc_device_name(dev: &nusb::DeviceInfo) -> String {
        if let Some(prod) = dev.product_string() {
            if !prod.trim().is_empty() {
                return prod.trim().to_string();
            }
        }
        format!(
            "UVC Camera {:04x}:{:04x}",
            dev.vendor_id(),
            dev.product_id()
        )
    }

    /// Resolve a user-supplied device selector (numeric index, `uvc:...` ID, or `vid:pid`) to a `nusb::DeviceInfo`.
    fn find_uvc_device(device: &str) -> Result<nusb::DeviceInfo> {
        let candidates: Vec<nusb::DeviceInfo> = nusb::list_devices()
            .map_err(|e| CameraError::Io(io::Error::other(format!("nusb list_devices: {e}"))))?
            .filter(is_uvc_device)
            .collect();

        if let Ok(idx) = device.parse::<usize>() {
            return candidates
                .into_iter()
                .nth(idx)
                .ok_or_else(|| CameraError::DeviceNotFound(device.to_string()));
        }

        let needle = device.to_ascii_lowercase();
        candidates
            .into_iter()
            .find(|dev| {
                let id = format_uvc_device_id(dev);
                let vid_pid = format!("{:04x}:{:04x}", dev.vendor_id(), dev.product_id());
                id == needle || vid_pid == needle
            })
            .ok_or_else(|| CameraError::DeviceNotFound(device.to_string()))
    }

    /// Claim a USB interface, detaching a kernel driver on Linux if needed.
    fn claim_uvc_interface(device: &Device, iface_num: u8) -> Result<Interface> {
        #[cfg(target_os = "linux")]
        let res = device.detach_and_claim_interface(iface_num);
        #[cfg(not(target_os = "linux"))]
        let res = device.claim_interface(iface_num);

        res.map_err(|err| map_usb_open_error(err, &format!("claim interface {iface_num}")))
    }

    /// Map `nusb::Error` into structured [`CameraError`].
    fn map_usb_open_error(err: nusb::Error, context: &str) -> CameraError {
        match err.kind() {
            io::ErrorKind::PermissionDenied => {
                CameraError::PermissionDenied(format!("UVC {context}: {err}"))
            }
            io::ErrorKind::ResourceBusy | io::ErrorKind::AddrInUse => CameraError::DeviceBusy,
            io::ErrorKind::NotFound => CameraError::DeviceNotFound(format!("UVC {context}: {err}")),
            _ => CameraError::Io(io::Error::new(err.kind(), format!("UVC {context}: {err}"))),
        }
    }

    /// Send the UVC VideoStreaming Commit control transfer (`VS_COMMIT SET_CUR`).
    fn send_vs_commit(
        vs_interface: &Interface,
        vs_iface_num: u8,
        commit_bytes: &[u8],
    ) -> Result<()> {
        let set_commit = Control {
            control_type: ControlType::Class,
            recipient: Recipient::Interface,
            request: UVC_SET_CUR,
            value: u16::from(VS_COMMIT_CONTROL) << 8,
            index: u16::from(vs_iface_num),
        };
        vs_interface
            .control_out_blocking(set_commit, commit_bytes, PROBE_COMMIT_TIMEOUT)
            .map(|_| ())
            .map_err(|e| map_probe_err(e, "VS_COMMIT SET_CUR"))
    }

    /// Execute the UVC VideoStreaming Probe (`SET_CUR` -> `GET_CUR`) and Commit (`SET_CUR`) handshake,
    /// returning both the parsed negotiation result and the exact committed wire bytes.
    fn negotiate_probe_commit(
        vs_interface: &Interface,
        vs_iface_num: u8,
        wire_len: usize,
        initial: &ProbeCommitControl,
    ) -> Result<(ProbeCommitControl, Vec<u8>)> {
        let probe_out = initial.to_bytes(wire_len)?;
        let set_probe = Control {
            control_type: ControlType::Class,
            recipient: Recipient::Interface,
            request: UVC_SET_CUR,
            value: u16::from(VS_PROBE_CONTROL) << 8,
            index: u16::from(vs_iface_num),
        };
        vs_interface
            .control_out_blocking(set_probe, &probe_out, PROBE_COMMIT_TIMEOUT)
            .map_err(|e| map_probe_err(e, "VS_PROBE SET_CUR"))?;

        let mut negotiated_buf = vec![0u8; wire_len];
        let get_probe = Control {
            control_type: ControlType::Class,
            recipient: Recipient::Interface,
            request: UVC_GET_CUR,
            value: u16::from(VS_PROBE_CONTROL) << 8,
            index: u16::from(vs_iface_num),
        };
        let n = vs_interface
            .control_in_blocking(get_probe, &mut negotiated_buf, PROBE_COMMIT_TIMEOUT)
            .map_err(|e| map_probe_err(e, "VS_PROBE GET_CUR"))?;
        let negotiated = ProbeCommitControl::from_bytes(&negotiated_buf[..n])?;

        let commit_bytes = negotiated.to_bytes(n)?;
        send_vs_commit(vs_interface, vs_iface_num, &commit_bytes)?;

        Ok((negotiated, commit_bytes))
    }

    fn map_probe_err(err: TransferError, step: &str) -> CameraError {
        match err {
            TransferError::Disconnected => {
                CameraError::Disconnected(format!("UVC device disconnected during {step}"))
            }
            TransferError::Stall => CameraError::FormatNotSupported,
            other => CameraError::Io(io::Error::other(format!("UVC {step}: {other}"))),
        }
    }

    /// Select the best Bulk-IN streaming endpoint from parsed descriptors for `vs_iface_num`.
    fn select_bulk_endpoint(
        descriptors: &UvcDeviceDescriptors,
        vs_iface_num: u8,
        preferred_endpoint: Option<u8>,
    ) -> Result<UvcStreamingEndpoint> {
        let mut bulk_candidates = descriptors
            .streaming_endpoints
            .iter()
            .copied()
            .filter(|ep| {
                ep.interface_number == vs_iface_num
                    && (ep.endpoint_address & 0x80) != 0
                    && ep.transfer_type == UvcEndpointTransferType::Bulk
            });

        if let Some(preferred_addr) = preferred_endpoint {
            if let Some(ep) = descriptors.streaming_endpoints.iter().copied().find(|ep| {
                ep.interface_number == vs_iface_num
                    && ep.endpoint_address == preferred_addr
                    && ep.transfer_type == UvcEndpointTransferType::Bulk
            }) {
                return Ok(ep);
            }
        }

        if let Some(ep) = bulk_candidates.next() {
            return Ok(ep);
        }

        // Distinguish isochronous-only UVC cameras with a clear actionable error.
        let has_isoc = descriptors.streaming_endpoints.iter().any(|ep| {
            ep.interface_number == vs_iface_num
                && (ep.endpoint_address & 0x80) != 0
                && ep.transfer_type == UvcEndpointTransferType::Isochronous
        });
        if has_isoc {
            return Err(CameraError::Io(io::Error::new(
                io::ErrorKind::Unsupported,
                "UVC device exposes only isochronous streaming endpoints, which are not yet supported by nusb 0.1; use the native OS backend or a bulk-streaming UVC device",
            )));
        }

        Err(CameraError::FormatNotSupported)
    }

    /// Compute nominal packed row stride in bytes for a negotiated [`PixelFormat`].
    const fn nominal_stride(width: u32, pixel_format: PixelFormat) -> usize {
        match pixel_format {
            PixelFormat::Yuyv | PixelFormat::Y16 => (width as usize) * 2,
            PixelFormat::Nv12 => width as usize,
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => (width as usize) * 3,
            PixelFormat::Bgra32 => (width as usize) * 4,
            PixelFormat::Mjpeg | PixelFormat::P010 | PixelFormat::Other(_) => 0,
        }
    }

    /// Convert a UVC 32-bit device PTS tick into microseconds when `clock_frequency_hz > 0`.
    fn pts_to_sensor_timestamp(
        pts: Option<u32>,
        clock_frequency_hz: u32,
        host_arrival_us: u64,
    ) -> (u64, ClockDomain) {
        if let (Some(raw_pts), true) = (pts, clock_frequency_hz > 0) {
            let us = (u128::from(raw_pts) * 1_000_000) / u128::from(clock_frequency_hz);
            (us as u64, ClockDomain::StreamRelative)
        } else {
            (host_arrival_us, ClockDomain::Monotonic)
        }
    }

    /// Push a completed [`AssembledUvcFrame`] into the backend's [`FrameSlot`].
    fn publish_assembled_frame(
        slot: &FrameSlot<UvcFrameItem>,
        frame: AssembledUvcFrame,
        sequence: &mut u64,
        clock_frequency_hz: u32,
    ) {
        *sequence = sequence.saturating_add(1);
        let arrival_us = monotonic_now_us();
        let (sensor_ts, clock_domain) =
            pts_to_sensor_timestamp(frame.pts, clock_frequency_hz, arrival_us);
        let _ = slot.push_latest(UvcFrameItem {
            data: frame.data,
            sequence: *sequence,
            sensor_timestamp_us: sensor_ts,
            host_arrival_timestamp_us: arrival_us,
            clock_domain,
        });
    }

    /// Static configuration passed to the background USB bulk-IN reader thread.
    struct BulkLoopConfig {
        vs_interface: Interface,
        vs_iface_num: u8,
        endpoint: u8,
        chunk_size: usize,
        max_payload_transfer_size: Option<usize>,
        commit_bytes: Vec<u8>,
        recommit_after_clear_halt: bool,
        clock_frequency_hz: u32,
        decode_limits: FrameDecodeLimits,
    }

    /// Background USB bulk-IN reader thread driving `nusb::transfer::Queue<RequestBuffer>`.
    fn run_bulk_capture_loop(
        cfg: BulkLoopConfig,
        stop_flag: Arc<AtomicBool>,
        slot: FrameSlot<UvcFrameItem>,
    ) {
        let BulkLoopConfig {
            vs_interface,
            vs_iface_num,
            endpoint,
            chunk_size,
            max_payload_transfer_size,
            commit_bytes,
            recommit_after_clear_halt,
            clock_frequency_hz,
            decode_limits,
        } = cfg;
        let mut queue = vs_interface.bulk_in_queue(endpoint);
        for _ in 0..INFLIGHT_TRANSFERS {
            queue.submit(RequestBuffer::new(chunk_size));
        }

        let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut assembler = UvcPayloadAssembler::new(decode_limits);
        let mut sequence = 0u64;
        let mut disconnected = false;
        let mut drained_on_exit = false;
        let mut fault_tracker = BulkFaultTracker::default();

        while !stop_flag.load(Ordering::Acquire) {
            if queue.pending() == 0 {
                queue.submit(RequestBuffer::new(chunk_size));
            }
            match queue.poll_next(&mut cx) {
                Poll::Pending => {
                    thread::park_timeout(Duration::from_millis(20));
                }
                Poll::Ready(completion) => match completion.status {
                    Ok(()) => {
                        fault_tracker.on_success();
                        let buf = completion.data;
                        match assembler.push_bulk_transfer(
                            &buf,
                            chunk_size,
                            max_payload_transfer_size,
                        ) {
                            Ok(Some(frame)) => {
                                publish_assembled_frame(
                                    &slot,
                                    frame,
                                    &mut sequence,
                                    clock_frequency_hz,
                                );
                                while let Some(extra) = assembler.pop_ready() {
                                    publish_assembled_frame(
                                        &slot,
                                        extra,
                                        &mut sequence,
                                        clock_frequency_hz,
                                    );
                                }
                            }
                            Ok(None) => {}
                            Err(_) => {
                                // Malformed or oversized segment dropped by assembler; still drain
                                // any valid frames completed earlier in the same coalesced transfer.
                                while let Some(extra) = assembler.pop_ready() {
                                    publish_assembled_frame(
                                        &slot,
                                        extra,
                                        &mut sequence,
                                        clock_frequency_hz,
                                    );
                                }
                            }
                        }
                        if !stop_flag.load(Ordering::Acquire) {
                            queue.submit(RequestBuffer::reuse(buf, chunk_size));
                        }
                    }
                    Err(TransferError::Disconnected) => {
                        disconnected = true;
                        slot.set_disconnected("UVC USB device disconnected");
                        break;
                    }
                    Err(TransferError::Cancelled) => {
                        if stop_flag.load(Ordering::Acquire) {
                            break;
                        }
                        queue.submit(RequestBuffer::reuse(completion.data, chunk_size));
                    }
                    Err(TransferError::Stall) => {
                        if stop_flag.load(Ordering::Acquire) {
                            break;
                        }
                        let outcome =
                            drain_cancelled_queue(&mut queue, &mut cx, BULK_DRAIN_TIMEOUT);
                        if outcome.disconnected || !outcome.drained {
                            disconnected = true;
                            drained_on_exit = true;
                            if !stop_flag.load(Ordering::Acquire) {
                                slot.set_disconnected(
                                    "UVC bulk endpoint stalled and failed to drain pending transfers",
                                );
                            }
                            break;
                        }
                        if stop_flag.load(Ordering::Acquire) {
                            drained_on_exit = true;
                            break;
                        }
                        if !restart_bulk_endpoint(
                            &mut queue,
                            &vs_interface,
                            vs_iface_num,
                            &commit_bytes,
                            recommit_after_clear_halt,
                            &stop_flag,
                        ) {
                            disconnected = true;
                            drained_on_exit = true;
                            if !stop_flag.load(Ordering::Acquire) {
                                slot.set_disconnected(
                                    "UVC bulk endpoint stalled and restart failed",
                                );
                            }
                            break;
                        }
                        assembler.reset();
                        if !stop_flag.load(Ordering::Acquire) {
                            for _ in 0..INFLIGHT_TRANSFERS {
                                queue.submit(RequestBuffer::new(chunk_size));
                            }
                        }
                    }
                    Err(TransferError::Fault | TransferError::Unknown) => {
                        if stop_flag.load(Ordering::Acquire) {
                            break;
                        }
                        match fault_tracker.on_fault() {
                            BulkFaultAction::DrainAndResubmit => {
                                let outcome =
                                    drain_cancelled_queue(&mut queue, &mut cx, BULK_DRAIN_TIMEOUT);
                                if outcome.disconnected || !outcome.drained {
                                    disconnected = true;
                                    drained_on_exit = true;
                                    if !stop_flag.load(Ordering::Acquire) {
                                        slot.set_disconnected(
                                            "UVC bulk transfer fault and failed to drain pending transfers",
                                        );
                                    }
                                    break;
                                }
                                if stop_flag.load(Ordering::Acquire) {
                                    drained_on_exit = true;
                                    break;
                                }
                                assembler.reset();
                                for _ in 0..INFLIGHT_TRANSFERS {
                                    queue.submit(RequestBuffer::new(chunk_size));
                                }
                            }
                            BulkFaultAction::ClearHaltAndResubmit => {
                                let outcome =
                                    drain_cancelled_queue(&mut queue, &mut cx, BULK_DRAIN_TIMEOUT);
                                if outcome.disconnected || !outcome.drained {
                                    disconnected = true;
                                    drained_on_exit = true;
                                    if !stop_flag.load(Ordering::Acquire) {
                                        slot.set_disconnected(
                                            "UVC bulk transfer fault and failed to drain pending transfers",
                                        );
                                    }
                                    break;
                                }
                                if stop_flag.load(Ordering::Acquire) {
                                    drained_on_exit = true;
                                    break;
                                }
                                if !restart_bulk_endpoint(
                                    &mut queue,
                                    &vs_interface,
                                    vs_iface_num,
                                    &commit_bytes,
                                    recommit_after_clear_halt,
                                    &stop_flag,
                                ) {
                                    disconnected = true;
                                    drained_on_exit = true;
                                    if !stop_flag.load(Ordering::Acquire) {
                                        slot.set_disconnected(
                                            "UVC bulk transfer fault and restart failed",
                                        );
                                    }
                                    break;
                                }
                                assembler.reset();
                                if !stop_flag.load(Ordering::Acquire) {
                                    for _ in 0..INFLIGHT_TRANSFERS {
                                        queue.submit(RequestBuffer::new(chunk_size));
                                    }
                                }
                            }
                            BulkFaultAction::Disconnect => {
                                disconnected = true;
                                slot.set_disconnected("UVC USB transfer fault");
                                break;
                            }
                        }
                    }
                },
            }
        }

        let drained = if drained_on_exit {
            !disconnected
        } else {
            let outcome = drain_cancelled_queue(&mut queue, &mut cx, BULK_DRAIN_TIMEOUT);
            if outcome.disconnected {
                disconnected = true;
            }
            outcome.drained
        };
        // Per nusb::transfer::Queue::clear_halt, only call clear_halt once queue.pending() == 0.
        // For bulk-streaming UVC endpoints (alt_setting == 0), CLEAR_FEATURE(ENDPOINT_HALT)
        // cleanly stops the device stream and resets its Data0/Data1 toggle before re-open.
        if drained && !disconnected {
            let _ = queue.clear_halt();
        }
    }

    impl CameraBackend for UvcBackend {
        fn open(&mut self, device: &str, config: &CameraConfig) -> Result<ResolvedConfig> {
            // Re-open contract: cleanly release any previously active stream/device first.
            let _ = self.stop();
            self.opened = None;
            self.controls = None;
            self.current_frame = None;

            let dev_info = find_uvc_device(device)?;
            let usb_dev = dev_info
                .open()
                .map_err(|e| map_usb_open_error(e, "open device"))?;

            let active_cfg = usb_dev.active_configuration().map_err(|e| {
                CameraError::Io(io::Error::other(format!("UVC active_configuration: {e}")))
            })?;
            let descriptors = parse_uvc_descriptors(active_cfg.descriptors().as_bytes())?;

            let (candidates, mode_refs) = descriptors.mode_candidates();
            let selected = select_best_mode(&candidates, config, cfg!(feature = "turbojpeg"))?;
            let mode_ref = mode_refs[selected.index];

            let vs_iface_num = mode_ref
                .vs_interface
                .or(descriptors.vs_interface)
                .ok_or_else(|| {
                    CameraError::DeviceNotFound(format!(
                        "device '{device}' has no UVC VideoStreaming interface"
                    ))
                })?;
            let vc_group = descriptors.vc_group_for_vs(vs_iface_num);
            let vc_iface_num = vc_group
                .map(|g| g.vc_interface)
                .or(descriptors.vc_interface)
                .ok_or_else(|| {
                    CameraError::DeviceNotFound(format!(
                        "device '{device}' has no UVC VideoControl interface"
                    ))
                })?;
            let wire_len = vc_group
                .map(|g| g.probe_commit_wire_len())
                .unwrap_or_else(|| descriptors.probe_commit_wire_len());
            let clock_frequency_hz = vc_group
                .map(|g| g.clock_frequency_hz)
                .unwrap_or(descriptors.clock_frequency_hz);
            let camera_terminal = vc_group
                .map(|g| g.camera_terminal)
                .unwrap_or(descriptors.camera_terminal);
            let processing_unit = vc_group
                .map(|g| g.processing_unit)
                .unwrap_or(descriptors.processing_unit);
            let preferred_endpoint = descriptors
                .streaming_interface(vs_iface_num)
                .and_then(|s| s.endpoint_address);

            let vc_interface = claim_uvc_interface(&usb_dev, vc_iface_num)?;
            let vs_interface = claim_uvc_interface(&usb_dev, vs_iface_num)?;

            let target_interval = if selected.target_fps > 0 {
                fps_to_interval_100ns(selected.target_fps)
            } else {
                mode_ref.default_interval_100ns
            };
            let initial_probe = ProbeCommitControl {
                bm_hint: 0x0001, // keep dwFrameInterval fixed where supported
                b_format_index: mode_ref.format_index,
                b_frame_index: mode_ref.frame_index,
                dw_frame_interval: target_interval,
                dw_max_video_frame_size: mode_ref.max_frame_buffer_size,
                ..ProbeCommitControl::default()
            };

            let (negotiated, commit_bytes) =
                negotiate_probe_commit(&vs_interface, vs_iface_num, wire_len, &initial_probe)?;

            let resolved_fps = if negotiated.dw_frame_interval > 0 {
                ((u64::from(super::descriptor::UVC_INTERVAL_TICKS_PER_SEC)
                    + u64::from(negotiated.dw_frame_interval) / 2)
                    / u64::from(negotiated.dw_frame_interval))
                .clamp(1, u64::from(u32::MAX)) as u32
            } else {
                selected.target_fps
            };

            let resolved = ResolvedConfig {
                width: selected.width,
                height: selected.height,
                fps: resolved_fps,
                pixel_format: selected.pixel_format,
                buffer_count: config.requested_buffer_count().max(1),
            };

            let raw_max_payload_transfer_size = if negotiated.dw_max_payload_transfer_size > 0 {
                Some(negotiated.dw_max_payload_transfer_size as usize)
            } else {
                None
            };
            let max_payload_transfer_size = if let Some(raw) = raw_max_payload_transfer_size {
                raw.clamp(512, MAX_BULK_CHUNK_BYTES)
            } else {
                DEFAULT_BULK_CHUNK_BYTES
            };

            self.controls = Some(UvcControls::new(
                vc_interface.clone(),
                vc_iface_num,
                camera_terminal,
                processing_unit,
            ));

            self.opened = Some(OpenedDevice {
                _device: usb_dev,
                _vc_interface: vc_interface,
                vs_interface,
                descriptors,
                vs_iface_num,
                preferred_endpoint,
                clock_frequency_hz,
                resolved: resolved.clone(),
                max_payload_transfer_size,
                raw_max_payload_transfer_size,
                commit_bytes,
                decode_limits: config.decode_limits_config(),
                timeout: config.timeout_duration(),
            });

            Ok(resolved)
        }

        fn start(&mut self) -> Result<()> {
            if self.stream.is_some() {
                return Ok(());
            }
            let opened = self.opened.as_ref().ok_or(CameraError::StreamNotStarted)?;
            let ep = select_bulk_endpoint(
                &opened.descriptors,
                opened.vs_iface_num,
                opened.preferred_endpoint,
            )?;

            let mut reset_alt_setting = false;
            if ep.alt_setting != 0 {
                opened
                    .vs_interface
                    .set_alt_setting(ep.alt_setting)
                    .map_err(|e| map_usb_open_error(e, "set_alt_setting"))?;
                reset_alt_setting = true;
            }

            // Round transfer request size up to a multiple of endpoint wMaxPacketSize (required by nusb bulk_in).
            let max_pkt = usize::from(ep.max_packet_size & 0x07FF).max(64);
            let chunk_size = opened
                .max_payload_transfer_size
                .div_ceil(max_pkt)
                .saturating_mul(max_pkt)
                .clamp(max_pkt, MAX_BULK_CHUNK_BYTES);

            self.slot.reset();
            let stop_flag = Arc::new(AtomicBool::new(false));
            let worker_stop = Arc::clone(&stop_flag);
            let worker_slot = self.slot.clone();
            let loop_cfg = BulkLoopConfig {
                vs_interface: opened.vs_interface.clone(),
                vs_iface_num: opened.vs_iface_num,
                endpoint: ep.endpoint_address,
                chunk_size,
                max_payload_transfer_size: opened.raw_max_payload_transfer_size,
                commit_bytes: opened.commit_bytes.clone(),
                recommit_after_clear_halt: should_recommit_after_clear_halt(ep.alt_setting),
                clock_frequency_hz: opened.clock_frequency_hz,
                decode_limits: opened.decode_limits,
            };

            let worker = thread::Builder::new()
                .name("rustcv-uvc-rx".to_string())
                .spawn(move || {
                    run_bulk_capture_loop(loop_cfg, worker_stop, worker_slot);
                })
                .map_err(CameraError::Io)?;

            self.stream = Some(ActiveStream {
                stop_flag,
                worker: Some(worker),
                vs_interface: opened.vs_interface.clone(),
                reset_alt_setting,
            });
            Ok(())
        }

        fn stop(&mut self) -> Result<()> {
            self.slot.close();
            if let Some(mut active) = self.stream.take() {
                active.stop_flag.store(true, Ordering::Release);
                if let Some(handle) = active.worker.take() {
                    handle.thread().unpark();
                    let _ = handle.join();
                }
                if active.reset_alt_setting {
                    let _ = active.vs_interface.set_alt_setting(0);
                }
            }
            self.current_frame = None;
            Ok(())
        }

        fn dequeue(&mut self) -> Result<RawFrame<'_>> {
            if self.stream.is_none() {
                return Err(CameraError::StreamNotStarted);
            }
            let opened = self.opened.as_ref().ok_or(CameraError::StreamNotStarted)?;
            let item = self.slot.take_timeout(opened.timeout)?;
            let width = opened.resolved.width;
            let height = opened.resolved.height;
            let pixel_format = opened.resolved.pixel_format;
            let stride = nominal_stride(width, pixel_format);

            self.current_frame = Some(item);
            let active = self.current_frame.as_ref().expect("just stored");
            Ok(RawFrame {
                index: 0,
                data: &active.data,
                width,
                height,
                stride,
                pixel_format,
                sequence: active.sequence,
                sensor_timestamp_us: active.sensor_timestamp_us,
                host_arrival_timestamp_us: active.host_arrival_timestamp_us,
                clock_domain: active.clock_domain,
                color_space: ColorSpace::Unknown,
                color_range: ColorRange::Unknown,
                metadata: None,
            })
        }

        fn cancel_handle(&self) -> Option<CancelHandle> {
            Some(self.slot.cancel_handle())
        }

        fn controls(&mut self) -> Option<&mut dyn CameraControls> {
            self.controls
                .as_mut()
                .map(|ctrl| ctrl as &mut dyn CameraControls)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn uvc_backend_lifecycle_before_open_is_safe_and_cancel_handle_persists() {
            let mut backend = UvcBackend::new();
            let cancel = backend
                .cancel_handle()
                .expect("UvcBackend must expose a CancelHandle");
            assert!(!cancel.is_cancelled());
            assert!(backend.controls().is_none());
            assert!(matches!(
                backend.start(),
                Err(CameraError::StreamNotStarted)
            ));
            assert!(matches!(
                backend.dequeue(),
                Err(CameraError::StreamNotStarted)
            ));
            assert!(backend.stop().is_ok());
            assert!(backend.stop().is_ok());

            // Non-existent device ID returns DeviceNotFound cleanly without panicking.
            let err = backend
                .open("uvc:ffff:ffff:255:255", &CameraConfig::new())
                .unwrap_err();
            assert!(matches!(err, CameraError::DeviceNotFound(_)));
        }

        #[test]
        fn pts_conversion_and_nominal_stride_are_accurate() {
            let (ts, dom) = pts_to_sensor_timestamp(Some(48_000), 48_000_000, 999);
            assert_eq!(ts, 1_000);
            assert_eq!(dom, ClockDomain::StreamRelative);

            let (ts_fallback, dom_fallback) = pts_to_sensor_timestamp(None, 48_000_000, 999);
            assert_eq!(ts_fallback, 999);
            assert_eq!(dom_fallback, ClockDomain::Monotonic);

            assert_eq!(nominal_stride(640, PixelFormat::Yuyv), 1280);
            assert_eq!(nominal_stride(640, PixelFormat::Nv12), 640);
            assert_eq!(nominal_stride(640, PixelFormat::Y16), 1280);
            assert_eq!(nominal_stride(640, PixelFormat::Mjpeg), 0);
        }

        #[test]
        fn bulk_fault_tracker_escalates_and_resets_on_success() {
            let mut tracker = BulkFaultTracker::default();
            assert_eq!(tracker.on_fault(), BulkFaultAction::DrainAndResubmit);
            assert_eq!(tracker.on_fault(), BulkFaultAction::ClearHaltAndResubmit);

            // A successful transfer resets the escalation sequence.
            tracker.on_success();
            assert_eq!(tracker.on_fault(), BulkFaultAction::DrainAndResubmit);
            assert_eq!(tracker.on_fault(), BulkFaultAction::ClearHaltAndResubmit);
            assert_eq!(tracker.on_fault(), BulkFaultAction::Disconnect);
            assert_eq!(tracker.on_fault(), BulkFaultAction::Disconnect);
        }

        #[test]
        fn recommit_after_clear_halt_applies_only_to_bulk_alt_zero() {
            assert!(should_recommit_after_clear_halt(0));
            assert!(!should_recommit_after_clear_halt(1));
            assert!(!should_recommit_after_clear_halt(3));
        }
    }
}

#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
pub use imp::UvcBackend;
