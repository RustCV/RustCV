//! Pure-Rust USB Video Class (UVC 1.1/1.5) descriptor parser and Probe/Commit wire codec.
//!
//! Compiled under `#[cfg(any(feature = "uvc", test))]` with zero OS or USB-driver dependencies
//! so unit tests, fuzzers, and Miri strict-provenance checks exercise the parser on every host.

use crate::error::{CameraError, Result};
use crate::hal::CameraMode;
#[cfg(any(all(feature = "uvc", not(target_arch = "wasm32")), test))]
use crate::negotiate::{FpsCapability, FrameRate, ModeCandidate};
use crate::pixel_format::PixelFormat;

/// USB interface class code for Video devices (`CC_VIDEO`).
pub const USB_CLASS_VIDEO: u8 = 0x0E;
/// USB VideoControl interface subclass (`SC_VIDEOCONTROL`).
pub const USB_SUBCLASS_VIDEOCONTROL: u8 = 0x01;
/// USB VideoStreaming interface subclass (`SC_VIDEOSTREAMING`).
pub const USB_SUBCLASS_VIDEOSTREAMING: u8 = 0x02;

/// Standard USB descriptor type: Interface (`0x04`).
pub const USB_DT_INTERFACE: u8 = 0x04;
/// Standard USB descriptor type: Endpoint (`0x05`).
pub const USB_DT_ENDPOINT: u8 = 0x05;
/// Class-specific USB Interface descriptor type (`CS_INTERFACE = 0x24`).
pub const USB_DT_CS_INTERFACE: u8 = 0x24;

/// VideoControl descriptor subtype: Header (`VC_HEADER`).
pub const VC_HEADER: u8 = 0x01;
/// VideoControl descriptor subtype: Input Terminal (`VC_INPUT_TERMINAL`).
pub const VC_INPUT_TERMINAL: u8 = 0x02;
/// VideoControl descriptor subtype: Processing Unit (`VC_PROCESSING_UNIT`).
pub const VC_PROCESSING_UNIT: u8 = 0x05;

/// Input terminal type for a camera sensor (`ITT_CAMERA`).
pub const ITT_CAMERA: u16 = 0x0201;

/// VideoStreaming descriptor subtype: Input Header (`VS_INPUT_HEADER`).
pub const VS_INPUT_HEADER: u8 = 0x01;
/// VideoStreaming descriptor subtype: Uncompressed Format (`VS_FORMAT_UNCOMPRESSED`).
pub const VS_FORMAT_UNCOMPRESSED: u8 = 0x04;
/// VideoStreaming descriptor subtype: Uncompressed Frame (`VS_FRAME_UNCOMPRESSED`).
pub const VS_FRAME_UNCOMPRESSED: u8 = 0x05;
/// VideoStreaming descriptor subtype: MJPEG Format (`VS_FORMAT_MJPEG`).
pub const VS_FORMAT_MJPEG: u8 = 0x06;
/// VideoStreaming descriptor subtype: MJPEG Frame (`VS_FRAME_MJPEG`).
pub const VS_FRAME_MJPEG: u8 = 0x07;

/// UVC 1.0 Probe/Commit wire structure length in bytes.
pub const PROBE_COMMIT_LEN_1_0: usize = 26;
/// UVC 1.1 Probe/Commit wire structure length in bytes.
pub const PROBE_COMMIT_LEN_1_1: usize = 34;
/// UVC 1.5 Probe/Commit wire structure length in bytes.
pub const PROBE_COMMIT_LEN_1_5: usize = 48;

/// UVC base GUID tail (`0000-0010-8000-00AA00389B71`) shared by standard FourCC GUIDs.
pub const UVC_STANDARD_GUID_TAIL: [u8; 12] = [
    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Standard UVC uncompressed GUID for YUY2 (`YUYV` 4:2:2).
pub const GUID_YUY2: [u8; 16] = [
    b'Y', b'U', b'Y', b'2', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Standard UVC uncompressed GUID for NV12 (4:2:0 semi-planar).
pub const GUID_NV12: [u8; 16] = [
    b'N', b'V', b'1', b'2', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Standard UVC uncompressed GUID for Y16 (16-bit monochrome / depth).
pub const GUID_Y16: [u8; 16] = [
    b'Y', b'1', b'6', b' ', 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Number of 100-nanosecond ticks in one second (`10_000_000`).
pub const UVC_INTERVAL_TICKS_PER_SEC: u32 = 10_000_000;

/// Parsed VideoControl Camera Terminal descriptor (`ITT_CAMERA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcCameraTerminal {
    /// Terminal ID (`bTerminalID`) used in `wIndex` high byte for CT control transfers.
    pub terminal_id: u8,
    /// Little-endian bitmap of supported Camera Terminal controls (`bmControls`).
    pub controls_bitmap: u32,
}

/// Parsed VideoControl Processing Unit descriptor (`VC_PROCESSING_UNIT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcProcessingUnit {
    /// Unit ID (`bUnitID`) used in `wIndex` high byte for PU control transfers.
    pub unit_id: u8,
    /// Little-endian bitmap of supported Processing Unit controls (`bmControls`).
    pub controls_bitmap: u32,
}

/// USB transfer type for a VideoStreaming endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvcEndpointTransferType {
    /// Isochronous endpoint (`bmAttributes & 0x03 == 1`).
    Isochronous,
    /// Bulk endpoint (`bmAttributes & 0x03 == 2`).
    Bulk,
    /// Other endpoint transfer type (Control / Interrupt).
    Other(u8),
}

/// VideoStreaming endpoint discovered in an interface alternate setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcStreamingEndpoint {
    /// USB interface number (`bInterfaceNumber`).
    pub interface_number: u8,
    /// Alternate setting (`bAlternateSetting`).
    pub alt_setting: u8,
    /// Endpoint address (`bEndpointAddress`, bit 7 set for IN).
    pub endpoint_address: u8,
    /// Endpoint transfer type.
    pub transfer_type: UvcEndpointTransferType,
    /// Raw `wMaxPacketSize` field.
    pub max_packet_size: u16,
}

/// Frame interval specification parsed from a UVC `VS_FRAME_*` descriptor (in 100ns units).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UvcFrameIntervals {
    /// Discrete list of frame intervals in 100ns units (e.g., `333_333` for 30 fps).
    Discrete(Vec<u32>),
    /// Continuous range of frame intervals in 100ns units.
    Continuous {
        /// Shortest interval (highest frame rate) in 100ns units.
        min_100ns: u32,
        /// Longest interval (lowest frame rate) in 100ns units.
        max_100ns: u32,
        /// Step increment in 100ns units.
        step_100ns: u32,
    },
}

/// Single UVC frame descriptor (`VS_FRAME_UNCOMPRESSED` or `VS_FRAME_MJPEG`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvcFrameDescriptor {
    /// 1-based UVC frame index (`bFrameIndex`).
    pub frame_index: u8,
    /// Frame width in pixels (`wWidth`).
    pub width: u32,
    /// Frame height in pixels (`wHeight`).
    pub height: u32,
    /// Maximum frame buffer size in bytes (`dwMaxVideoFrameBufferSize`).
    pub max_frame_buffer_size: u32,
    /// Default frame interval in 100ns units (`dwDefaultFrameInterval`).
    pub default_interval_100ns: u32,
    /// Supported frame intervals in 100ns units.
    pub intervals: UvcFrameIntervals,
}

/// Single UVC format descriptor (`VS_FORMAT_UNCOMPRESSED` or `VS_FORMAT_MJPEG`) and its frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvcFormatDescriptor {
    /// VideoStreaming interface number (`bInterfaceNumber`) advertising this format.
    pub vs_interface: Option<u8>,
    /// 1-based UVC format index (`bFormatIndex`).
    pub format_index: u8,
    /// Mapped [`PixelFormat`].
    pub pixel_format: PixelFormat,
    /// Default frame index (`bDefaultFrameIndex`).
    pub default_frame_index: u8,
    /// Frame descriptors belonging to this format.
    pub frames: Vec<UvcFrameDescriptor>,
}

/// Reference tying a [`ModeCandidate`] index back to its UVC interface, format, and frame indices.
#[cfg(any(all(feature = "uvc", not(target_arch = "wasm32")), test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UvcModeRef {
    pub vs_interface: Option<u8>,
    pub format_index: u8,
    pub frame_index: u8,
    pub default_interval_100ns: u32,
    pub max_frame_buffer_size: u32,
}

/// Parsed UVC VideoControl interface group (`VC_HEADER` and its control units).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvcVideoControlGroup {
    /// VideoControl interface number (`bInterfaceNumber`).
    pub vc_interface: u8,
    /// UVC specification version in BCD (`0x0100`, `0x0110`, `0x0150`).
    pub bcd_uvc: u16,
    /// VideoControl clock frequency in Hz (`dwClockFrequency`, may be `0` in UVC 1.5).
    pub clock_frequency_hz: u32,
    /// VideoStreaming interface numbers bound to this group via `VC_HEADER.baInterfaceNr`.
    pub vs_interfaces: Vec<u8>,
    /// Camera Terminal (`ITT_CAMERA`) descriptor belonging to this group, if present.
    pub camera_terminal: Option<UvcCameraTerminal>,
    /// Processing Unit (`VC_PROCESSING_UNIT`) descriptor belonging to this group, if present.
    pub processing_unit: Option<UvcProcessingUnit>,
}

impl UvcVideoControlGroup {
    /// Return the expected UVC Probe/Commit wire length (`26`, `34`, or `48`) for [`Self::bcd_uvc`].
    pub const fn probe_commit_wire_len(&self) -> usize {
        UvcDeviceDescriptors::probe_commit_wire_len_for_bcd(self.bcd_uvc)
    }
}

/// Parsed UVC VideoStreaming interface metadata and its owning VideoControl interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcStreamingInterface {
    /// VideoStreaming interface number (`bInterfaceNumber`).
    pub vs_interface: u8,
    /// Owning VideoControl interface number (from `baInterfaceNr` or preceding-VC fallback).
    pub vc_interface: Option<u8>,
    /// Streaming endpoint address advertised in this interface's `VS_INPUT_HEADER`, if found.
    pub endpoint_address: Option<u8>,
}

/// Complete parsed UVC VideoControl and VideoStreaming descriptor topology.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UvcDeviceDescriptors {
    /// UVC specification version in BCD (`0x0100`, `0x0110`, `0x0150`).
    pub bcd_uvc: u16,
    /// VideoControl clock frequency in Hz (`dwClockFrequency`, may be `0` in UVC 1.5).
    pub clock_frequency_hz: u32,
    /// VideoControl interface number, if found.
    pub vc_interface: Option<u8>,
    /// Primary VideoStreaming interface number, if found.
    pub vs_interface: Option<u8>,
    /// Streaming endpoint address advertised in `VS_INPUT_HEADER`, if found.
    pub vs_endpoint_address: Option<u8>,
    /// All VideoControl interface groups discovered in this configuration.
    pub vc_groups: Vec<UvcVideoControlGroup>,
    /// All VideoStreaming interfaces discovered in this configuration.
    pub vs_interfaces: Vec<UvcStreamingInterface>,
    /// All VideoStreaming endpoints discovered across interface alternate settings.
    pub streaming_endpoints: Vec<UvcStreamingEndpoint>,
    /// Camera Terminal (`ITT_CAMERA`) descriptor, if present.
    pub camera_terminal: Option<UvcCameraTerminal>,
    /// Processing Unit (`VC_PROCESSING_UNIT`) descriptor, if present.
    pub processing_unit: Option<UvcProcessingUnit>,
    /// Parsed VideoStreaming format descriptors and their child frame descriptors.
    pub formats: Vec<UvcFormatDescriptor>,
}

/// Convert a UVC 100ns frame interval to rounded milli-fps (`1.0 fps = 1_000`), returning `None` on zero.
#[inline]
fn interval_100ns_to_milli_fps(interval_100ns: u32) -> Option<u64> {
    if interval_100ns == 0 {
        return None;
    }
    let den = u128::from(interval_100ns);
    let milli = (u128::from(UVC_INTERVAL_TICKS_PER_SEC) * 1_000 + den / 2) / den;
    Some(milli.min(u128::from(u64::MAX)) as u64)
}

/// Convert a UVC 100ns frame interval to rounded integer FPS (`>= 1`), returning `None` on zero.
#[inline]
fn interval_100ns_to_rounded_fps(interval_100ns: u32) -> Option<u32> {
    if interval_100ns == 0 {
        return None;
    }
    let den = u128::from(interval_100ns);
    let fps = (u128::from(UVC_INTERVAL_TICKS_PER_SEC) + den / 2) / den;
    Some(fps.clamp(1, u128::from(u32::MAX)) as u32)
}

/// Convert a target FPS into a UVC 100ns frame interval (clamped to `>= 1`).
#[cfg(any(all(feature = "uvc", not(target_arch = "wasm32")), test))]
#[inline]
pub(crate) fn fps_to_interval_100ns(fps: u32) -> u32 {
    if fps == 0 {
        return UVC_INTERVAL_TICKS_PER_SEC / 30;
    }
    (UVC_INTERVAL_TICKS_PER_SEC / fps).max(1)
}

/// Map a 16-byte UVC `VS_FORMAT_UNCOMPRESSED` GUID to a [`PixelFormat`].
pub fn pixel_format_from_uvc_guid(guid: &[u8; 16]) -> PixelFormat {
    if guid == &GUID_YUY2 {
        return PixelFormat::Yuyv;
    }
    if guid == &GUID_NV12 {
        return PixelFormat::Nv12;
    }
    if guid == &GUID_Y16 {
        return PixelFormat::Y16;
    }
    let fcc = u32::from_le_bytes([guid[0], guid[1], guid[2], guid[3]]);
    if guid[4..16] == UVC_STANDARD_GUID_TAIL {
        if &guid[0..4] == b"YUY2" {
            PixelFormat::Yuyv
        } else {
            PixelFormat::from_fourcc(fcc)
        }
    } else {
        PixelFormat::Other(fcc)
    }
}

impl UvcDeviceDescriptors {
    /// Return the expected UVC Probe/Commit wire length (`26`, `34`, or `48`) for a BCD UVC version.
    pub const fn probe_commit_wire_len_for_bcd(bcd_uvc: u16) -> usize {
        if bcd_uvc >= 0x0150 {
            PROBE_COMMIT_LEN_1_5
        } else if bcd_uvc >= 0x0110 {
            PROBE_COMMIT_LEN_1_1
        } else {
            PROBE_COMMIT_LEN_1_0
        }
    }

    /// Return the expected UVC Probe/Commit wire length (`26`, `34`, or `48`) for [`Self::bcd_uvc`].
    pub const fn probe_commit_wire_len(&self) -> usize {
        Self::probe_commit_wire_len_for_bcd(self.bcd_uvc)
    }

    /// Look up parsed metadata for a specific VideoStreaming interface number.
    pub fn streaming_interface(&self, vs_iface: u8) -> Option<&UvcStreamingInterface> {
        self.vs_interfaces
            .iter()
            .find(|s| s.vs_interface == vs_iface)
    }

    /// Resolve the owning [`UvcVideoControlGroup`] for a VideoStreaming interface number.
    ///
    /// Prefers an explicit `VC_HEADER.baInterfaceNr` match, then the interface's recorded
    /// fallback `vc_interface`, and finally the first discovered VideoControl group.
    pub fn vc_group_for_vs(&self, vs_iface: u8) -> Option<&UvcVideoControlGroup> {
        if let Some(group) = self
            .vc_groups
            .iter()
            .find(|g| g.vs_interfaces.contains(&vs_iface))
        {
            return Some(group);
        }
        if let Some(vc_iface) = self
            .streaming_interface(vs_iface)
            .and_then(|s| s.vc_interface)
        {
            if let Some(group) = self.vc_groups.iter().find(|g| g.vc_interface == vc_iface) {
                return Some(group);
            }
        }
        self.vc_groups.first()
    }

    /// Convert all parsed format/frame descriptors into HAL [`CameraMode`] entries.
    pub fn camera_modes(&self) -> Vec<CameraMode> {
        let mut modes = Vec::new();
        for fmt in &self.formats {
            for frame in &fmt.frames {
                if frame.width == 0 || frame.height == 0 {
                    continue;
                }
                let (min_fps, max_fps) = match &frame.intervals {
                    UvcFrameIntervals::Discrete(intervals) => {
                        let mut min_v = u32::MAX;
                        let mut max_v = 0u32;
                        for &iv in intervals {
                            if let Some(fps) = interval_100ns_to_rounded_fps(iv) {
                                min_v = min_v.min(fps);
                                max_v = max_v.max(fps);
                            }
                        }
                        if max_v == 0 {
                            let def = interval_100ns_to_rounded_fps(frame.default_interval_100ns)
                                .unwrap_or(0);
                            (def, def)
                        } else {
                            (min_v, max_v)
                        }
                    }
                    UvcFrameIntervals::Continuous {
                        min_100ns,
                        max_100ns,
                        ..
                    } => {
                        // Shorter interval => higher FPS; longer interval => lower FPS.
                        let lo = (*min_100ns).min(*max_100ns);
                        let hi = (*min_100ns).max(*max_100ns);
                        let max_f = interval_100ns_to_rounded_fps(lo).unwrap_or(0);
                        let min_f = interval_100ns_to_rounded_fps(hi).unwrap_or(max_f);
                        (min_f, max_f)
                    }
                };
                modes.push(CameraMode {
                    width: frame.width,
                    height: frame.height,
                    min_fps,
                    max_fps,
                    pixel_format: fmt.pixel_format,
                });
            }
        }
        modes
    }

    /// Build [`ModeCandidate`] entries paired with [`UvcModeRef`] for [`crate::negotiate::select_best_mode`].
    #[cfg(any(all(feature = "uvc", not(target_arch = "wasm32")), test))]
    pub(crate) fn mode_candidates(&self) -> (Vec<ModeCandidate>, Vec<UvcModeRef>) {
        let mut candidates = Vec::new();
        let mut refs = Vec::new();
        for fmt in &self.formats {
            for frame in &fmt.frames {
                if frame.width == 0 || frame.height == 0 {
                    continue;
                }
                let fps_caps = match &frame.intervals {
                    UvcFrameIntervals::Discrete(intervals) => {
                        let rates: Vec<FrameRate> = intervals
                            .iter()
                            .filter_map(|&iv| FrameRate::new(UVC_INTERVAL_TICKS_PER_SEC, iv))
                            .collect();
                        if !rates.is_empty() {
                            FpsCapability::Discrete(rates)
                        } else if let Some(def) =
                            FrameRate::new(UVC_INTERVAL_TICKS_PER_SEC, frame.default_interval_100ns)
                        {
                            FpsCapability::Discrete(vec![def])
                        } else {
                            FpsCapability::Unknown
                        }
                    }
                    UvcFrameIntervals::Continuous {
                        min_100ns,
                        max_100ns,
                        ..
                    } => {
                        let lo = (*min_100ns).min(*max_100ns);
                        let hi = (*min_100ns).max(*max_100ns);
                        match (
                            interval_100ns_to_milli_fps(hi),
                            interval_100ns_to_milli_fps(lo),
                        ) {
                            (Some(min_milli_fps), Some(max_milli_fps)) => FpsCapability::Range {
                                min_milli_fps,
                                max_milli_fps,
                            },
                            _ => FpsCapability::Unknown,
                        }
                    }
                };
                let index = candidates.len();
                candidates.push(ModeCandidate {
                    index,
                    pixel_format: fmt.pixel_format,
                    width: frame.width,
                    height: frame.height,
                    fps_caps,
                });
                refs.push(UvcModeRef {
                    vs_interface: fmt.vs_interface,
                    format_index: fmt.format_index,
                    frame_index: frame.frame_index,
                    default_interval_100ns: frame.default_interval_100ns,
                    max_frame_buffer_size: frame.max_frame_buffer_size,
                });
            }
        }
        (candidates, refs)
    }
}

/// Read up to 4 little-endian bytes from `slice` into a `u32` control bitmask.
fn read_controls_bitmap(slice: &[u8]) -> u32 {
    let mut bytes = [0u8; 4];
    let n = slice.len().min(4);
    bytes[..n].copy_from_slice(&slice[..n]);
    u32::from_le_bytes(bytes)
}

#[inline]
fn read_u16_le(slice: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = slice.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

#[inline]
fn read_u32_le(slice: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = slice.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
fn read_u64_le(slice: &[u8], offset: usize) -> Option<u64> {
    let bytes: [u8; 8] = slice.get(offset..offset + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Parse a `VS_FRAME_UNCOMPRESSED` or `VS_FRAME_MJPEG` descriptor body.
fn parse_vs_frame(entry: &[u8]) -> Result<UvcFrameDescriptor> {
    if entry.len() < 26 {
        return Err(CameraError::DecodeError(format!(
            "truncated UVC VS_FRAME descriptor ({} < 26 bytes)",
            entry.len()
        )));
    }
    let frame_index = entry[3];
    let width = u32::from(read_u16_le(entry, 5).unwrap_or(0));
    let height = u32::from(read_u16_le(entry, 7).unwrap_or(0));
    let max_frame_buffer_size = read_u32_le(entry, 17).unwrap_or(0);
    let default_interval_100ns = read_u32_le(entry, 21).unwrap_or(0);
    let interval_type = entry[25];

    let intervals = if interval_type == 0 {
        if entry.len() < 38 {
            return Err(CameraError::DecodeError(format!(
                "truncated continuous UVC VS_FRAME descriptor ({} < 38 bytes)",
                entry.len()
            )));
        }
        UvcFrameIntervals::Continuous {
            min_100ns: read_u32_le(entry, 26).unwrap_or(0),
            max_100ns: read_u32_le(entry, 30).unwrap_or(0),
            step_100ns: read_u32_le(entry, 34).unwrap_or(0),
        }
    } else {
        let count = usize::from(interval_type);
        let needed = count
            .checked_mul(4)
            .and_then(|n| 26usize.checked_add(n))
            .ok_or_else(|| {
                CameraError::DecodeError("UVC VS_FRAME interval length overflow".to_string())
            })?;
        if entry.len() < needed {
            return Err(CameraError::DecodeError(format!(
                "truncated discrete UVC VS_FRAME descriptor ({} < {needed} bytes)",
                entry.len()
            )));
        }
        let mut discrete = Vec::with_capacity(count);
        for idx in 0..count {
            let off = 26 + idx * 4;
            if let Some(iv) = read_u32_le(entry, off) {
                discrete.push(iv);
            }
        }
        UvcFrameIntervals::Discrete(discrete)
    };

    Ok(UvcFrameDescriptor {
        frame_index,
        width,
        height,
        max_frame_buffer_size,
        default_interval_100ns,
        intervals,
    })
}

/// Active interface context tracked while walking concatenated USB descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveInterface {
    Other,
    VideoControl { iface_num: u8 },
    VideoStreaming { iface_num: u8, alt_setting: u8 },
}

fn ensure_vc_group(
    groups: &mut Vec<UvcVideoControlGroup>,
    iface_num: u8,
) -> &mut UvcVideoControlGroup {
    if let Some(idx) = groups.iter().position(|g| g.vc_interface == iface_num) {
        return &mut groups[idx];
    }
    groups.push(UvcVideoControlGroup {
        vc_interface: iface_num,
        bcd_uvc: 0,
        clock_frequency_hz: 0,
        vs_interfaces: Vec::new(),
        camera_terminal: None,
        processing_unit: None,
    });
    groups.last_mut().expect("just pushed")
}

fn ensure_vs_interface(
    interfaces: &mut Vec<UvcStreamingInterface>,
    iface_num: u8,
    fallback_vc: Option<u8>,
) -> &mut UvcStreamingInterface {
    if let Some(idx) = interfaces.iter().position(|s| s.vs_interface == iface_num) {
        return &mut interfaces[idx];
    }
    interfaces.push(UvcStreamingInterface {
        vs_interface: iface_num,
        vc_interface: fallback_vc,
        endpoint_address: None,
    });
    interfaces.last_mut().expect("just pushed")
}

/// Parse concatenated USB configuration/interface descriptors into [`UvcDeviceDescriptors`].
///
/// Rejects malformed descriptor chains (zero-length, `< 2` bytes, or `bLength` exceeding
/// the remaining buffer) without panicking or looping. Unknown descriptor types and subtypes
/// are skipped safely.
pub fn parse_uvc_descriptors(raw_descriptors: &[u8]) -> Result<UvcDeviceDescriptors> {
    let mut out = UvcDeviceDescriptors::default();
    let mut offset = 0usize;
    let mut active_iface = ActiveInterface::Other;
    let mut active_format: Option<(usize, bool)> = None; // (index into out.formats, is_mjpeg)
    let mut last_vc_iface: Option<u8> = None;

    while offset < raw_descriptors.len() {
        let remaining = &raw_descriptors[offset..];
        if remaining.len() < 2 {
            return Err(CameraError::DecodeError(
                "truncated trailing USB descriptor (< 2 bytes)".to_string(),
            ));
        }
        let b_length = usize::from(remaining[0]);
        if b_length < 2 || b_length > remaining.len() {
            return Err(CameraError::DecodeError(format!(
                "invalid USB descriptor bLength={b_length} (remaining={})",
                remaining.len()
            )));
        }
        let entry = &remaining[..b_length];
        let b_desc_type = entry[1];

        match b_desc_type {
            USB_DT_INTERFACE => {
                if entry.len() < 9 {
                    return Err(CameraError::DecodeError(format!(
                        "truncated USB interface descriptor ({} < 9 bytes)",
                        entry.len()
                    )));
                }
                let iface_num = entry[2];
                let alt_setting = entry[3];
                let class = entry[5];
                let subclass = entry[6];
                active_format = None;

                if class == USB_CLASS_VIDEO && subclass == USB_SUBCLASS_VIDEOCONTROL {
                    ensure_vc_group(&mut out.vc_groups, iface_num);
                    last_vc_iface = Some(iface_num);
                    active_iface = ActiveInterface::VideoControl { iface_num };
                } else if class == USB_CLASS_VIDEO && subclass == USB_SUBCLASS_VIDEOSTREAMING {
                    ensure_vs_interface(&mut out.vs_interfaces, iface_num, last_vc_iface);
                    active_iface = ActiveInterface::VideoStreaming {
                        iface_num,
                        alt_setting,
                    };
                } else {
                    active_iface = ActiveInterface::Other;
                }
            }
            USB_DT_ENDPOINT => {
                if let ActiveInterface::VideoStreaming {
                    iface_num,
                    alt_setting,
                } = active_iface
                {
                    if entry.len() < 7 {
                        return Err(CameraError::DecodeError(format!(
                            "truncated USB endpoint descriptor ({} < 7 bytes)",
                            entry.len()
                        )));
                    }
                    let endpoint_address = entry[2];
                    let transfer_type = match entry[3] & 0x03 {
                        1 => UvcEndpointTransferType::Isochronous,
                        2 => UvcEndpointTransferType::Bulk,
                        other => UvcEndpointTransferType::Other(other),
                    };
                    let max_packet_size = read_u16_le(entry, 4).unwrap_or(0);
                    out.streaming_endpoints.push(UvcStreamingEndpoint {
                        interface_number: iface_num,
                        alt_setting,
                        endpoint_address,
                        transfer_type,
                        max_packet_size,
                    });
                }
            }
            USB_DT_CS_INTERFACE if entry.len() >= 3 => {
                let subtype = entry[2];
                match active_iface {
                    ActiveInterface::VideoControl { iface_num } => {
                        let vc_group = ensure_vc_group(&mut out.vc_groups, iface_num);
                        match subtype {
                            VC_HEADER => {
                                if entry.len() < 12 {
                                    return Err(CameraError::DecodeError(format!(
                                        "truncated UVC VC_HEADER ({} < 12 bytes)",
                                        entry.len()
                                    )));
                                }
                                let in_collection = usize::from(entry[11]);
                                if entry.len() < 12 + in_collection {
                                    return Err(CameraError::DecodeError(format!(
                                        "truncated UVC VC_HEADER interface collection ({} < {} bytes)",
                                        entry.len(),
                                        12 + in_collection
                                    )));
                                }
                                vc_group.bcd_uvc = read_u16_le(entry, 3).unwrap_or(0);
                                vc_group.clock_frequency_hz = read_u32_le(entry, 7).unwrap_or(0);
                                vc_group.vs_interfaces.clear();
                                for &vs_num in &entry[12..12 + in_collection] {
                                    if !vc_group.vs_interfaces.contains(&vs_num) {
                                        vc_group.vs_interfaces.push(vs_num);
                                    }
                                }
                            }
                            VC_INPUT_TERMINAL => {
                                if entry.len() < 8 {
                                    return Err(CameraError::DecodeError(format!(
                                        "truncated UVC VC_INPUT_TERMINAL ({} < 8 bytes)",
                                        entry.len()
                                    )));
                                }
                                let terminal_id = entry[3];
                                let terminal_type = read_u16_le(entry, 4).unwrap_or(0);
                                if terminal_type == ITT_CAMERA {
                                    let controls_bitmap = if entry.len() >= 15 {
                                        let ctrl_size = usize::from(entry[14]);
                                        if entry.len() < 15 + ctrl_size {
                                            return Err(CameraError::DecodeError(format!(
                                                "truncated UVC ITT_CAMERA bmControls ({} < {} bytes)",
                                                entry.len(),
                                                15 + ctrl_size
                                            )));
                                        }
                                        read_controls_bitmap(&entry[15..15 + ctrl_size])
                                    } else {
                                        0
                                    };
                                    vc_group.camera_terminal = Some(UvcCameraTerminal {
                                        terminal_id,
                                        controls_bitmap,
                                    });
                                }
                            }
                            VC_PROCESSING_UNIT => {
                                if entry.len() < 9 {
                                    return Err(CameraError::DecodeError(format!(
                                        "truncated UVC VC_PROCESSING_UNIT ({} < 9 bytes)",
                                        entry.len()
                                    )));
                                }
                                let unit_id = entry[3];
                                let ctrl_size = usize::from(entry[7]);
                                if entry.len() < 8 + ctrl_size {
                                    return Err(CameraError::DecodeError(format!(
                                        "truncated UVC VC_PROCESSING_UNIT bmControls ({} < {} bytes)",
                                        entry.len(),
                                        8 + ctrl_size
                                    )));
                                }
                                let controls_bitmap =
                                    read_controls_bitmap(&entry[8..8 + ctrl_size]);
                                vc_group.processing_unit = Some(UvcProcessingUnit {
                                    unit_id,
                                    controls_bitmap,
                                });
                            }
                            _ => {}
                        }
                    }
                    ActiveInterface::VideoStreaming { iface_num, .. } => match subtype {
                        VS_INPUT_HEADER => {
                            if entry.len() < 13 {
                                return Err(CameraError::DecodeError(format!(
                                    "truncated UVC VS_INPUT_HEADER ({} < 13 bytes)",
                                    entry.len()
                                )));
                            }
                            let vs = ensure_vs_interface(
                                &mut out.vs_interfaces,
                                iface_num,
                                last_vc_iface,
                            );
                            vs.endpoint_address = Some(entry[6]);
                        }
                        VS_FORMAT_UNCOMPRESSED => {
                            if entry.len() < 27 {
                                return Err(CameraError::DecodeError(format!(
                                    "truncated UVC VS_FORMAT_UNCOMPRESSED ({} < 27 bytes)",
                                    entry.len()
                                )));
                            }
                            let format_index = entry[3];
                            let mut guid = [0u8; 16];
                            guid.copy_from_slice(&entry[5..21]);
                            let pixel_format = pixel_format_from_uvc_guid(&guid);
                            let default_frame_index = entry[22];
                            let idx = out.formats.len();
                            out.formats.push(UvcFormatDescriptor {
                                vs_interface: Some(iface_num),
                                format_index,
                                pixel_format,
                                default_frame_index,
                                frames: Vec::new(),
                            });
                            active_format = Some((idx, false));
                        }
                        VS_FORMAT_MJPEG => {
                            if entry.len() < 11 {
                                return Err(CameraError::DecodeError(format!(
                                    "truncated UVC VS_FORMAT_MJPEG ({} < 11 bytes)",
                                    entry.len()
                                )));
                            }
                            let format_index = entry[3];
                            let default_frame_index = entry[6];
                            let idx = out.formats.len();
                            out.formats.push(UvcFormatDescriptor {
                                vs_interface: Some(iface_num),
                                format_index,
                                pixel_format: PixelFormat::Mjpeg,
                                default_frame_index,
                                frames: Vec::new(),
                            });
                            active_format = Some((idx, true));
                        }
                        VS_FRAME_UNCOMPRESSED => {
                            let frame = parse_vs_frame(entry)?;
                            if let Some((fmt_idx, false)) = active_format {
                                out.formats[fmt_idx].frames.push(frame);
                            }
                        }
                        VS_FRAME_MJPEG => {
                            let frame = parse_vs_frame(entry)?;
                            if let Some((fmt_idx, true)) = active_format {
                                out.formats[fmt_idx].frames.push(frame);
                            }
                        }
                        _ => {}
                    },
                    ActiveInterface::Other => {}
                }
            }
            _ => {}
        }

        offset += b_length;
    }

    // Bind every VS interface to its owning VC group (explicit baInterfaceNr wins over fallback).
    let first_vc = out.vc_groups.first().map(|g| g.vc_interface);
    for vs in &mut out.vs_interfaces {
        if let Some(group) = out
            .vc_groups
            .iter()
            .find(|g| g.vs_interfaces.contains(&vs.vs_interface))
        {
            vs.vc_interface = Some(group.vc_interface);
        } else if vs.vc_interface.is_none() {
            vs.vc_interface = first_vc;
        }
    }

    // Populate legacy top-level fields from the primary usable VS interface (or first VC group).
    let primary_vs = out
        .formats
        .first()
        .and_then(|f| f.vs_interface)
        .or_else(|| out.vs_interfaces.first().map(|s| s.vs_interface));
    if let Some(vs_iface) = primary_vs {
        out.vs_interface = Some(vs_iface);
        out.vs_endpoint_address = out
            .streaming_interface(vs_iface)
            .and_then(|s| s.endpoint_address);
        if let Some((vc_iface, bcd_uvc, clock_hz, ct, pu)) =
            out.vc_group_for_vs(vs_iface).map(|g| {
                (
                    g.vc_interface,
                    g.bcd_uvc,
                    g.clock_frequency_hz,
                    g.camera_terminal,
                    g.processing_unit,
                )
            })
        {
            out.vc_interface = Some(vc_iface);
            out.bcd_uvc = bcd_uvc;
            out.clock_frequency_hz = clock_hz;
            out.camera_terminal = ct;
            out.processing_unit = pu;
        }
    } else if let Some((vc_iface, bcd_uvc, clock_hz, ct, pu, first_vs)) =
        out.vc_groups.first().map(|g| {
            (
                g.vc_interface,
                g.bcd_uvc,
                g.clock_frequency_hz,
                g.camera_terminal,
                g.processing_unit,
                g.vs_interfaces.first().copied(),
            )
        })
    {
        out.vc_interface = Some(vc_iface);
        out.bcd_uvc = bcd_uvc;
        out.clock_frequency_hz = clock_hz;
        out.camera_terminal = ct;
        out.processing_unit = pu;
        out.vs_interface = first_vs;
    }

    Ok(out)
}

/// UVC 1.0 / 1.1 / 1.5 Video Probe and Commit control payload (26, 34, or 48 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProbeCommitControl {
    /// Bitfield indicating which fields must be kept fixed (`bmHint`).
    pub bm_hint: u16,
    /// Selected format descriptor index (`bFormatIndex`).
    pub b_format_index: u8,
    /// Selected frame descriptor index (`bFrameIndex`).
    pub b_frame_index: u8,
    /// Frame interval in 100ns units (`dwFrameInterval`).
    pub dw_frame_interval: u32,
    /// Key frame rate in key-frame per video-frame units (`wKeyFrameRate`).
    pub w_key_frame_rate: u16,
    /// P-frame rate (`wPFrameRate`).
    pub w_p_frame_rate: u16,
    /// Compression quality (`wCompQuality`).
    pub w_comp_quality: u16,
    /// Window size for average bit rate (`wCompWindowSize`).
    pub w_comp_window_size: u16,
    /// Internal video streaming interface latency in ms (`wDelay`).
    pub w_delay: u16,
    /// Maximum video frame or codec-specific segment size in bytes (`dwMaxVideoFrameSize`).
    pub dw_max_video_frame_size: u32,
    /// Maximum payload bytes the device can transmit/receive per transfer (`dwMaxPayloadTransferSize`).
    pub dw_max_payload_transfer_size: u32,
    /// Device clock frequency in Hz (UVC 1.1+, `dwClockFrequency`).
    pub dw_clock_frequency: u32,
    /// Framing info flags (UVC 1.1+, `bmFramingInfo`).
    pub bm_framing_info: u8,
    /// Preferred payload format version (UVC 1.1+, `bPreferedVersion`).
    pub b_prefered_version: u8,
    /// Minimum supported payload format version (UVC 1.1+, `bMinVersion`).
    pub b_min_version: u8,
    /// Maximum supported payload format version (UVC 1.1+, `bMaxVersion`).
    pub b_max_version: u8,
    /// Simulcast / stream usage bitmap (UVC 1.5, `bUsage`).
    pub b_usage: u8,
    /// Luma bit depth minus 8 (UVC 1.5, `bBitDepthLuma`).
    pub b_bit_depth_luma: u8,
    /// Stream settings flags (UVC 1.5, `bmSettings`).
    pub bm_settings: u8,
    /// Maximum number of reference frames plus 1 (UVC 1.5, `bMaxNumberOfRefFramesPlus1`).
    pub b_max_number_of_ref_frames_plus_1: u8,
    /// Rate control mode bitmap (UVC 1.5, `bmRateControlModes`).
    pub bm_rate_control_modes: u16,
    /// Stream layout bitmap (UVC 1.5, `bmLayoutPerStream`).
    pub bm_layout_per_stream: u64,
}

impl ProbeCommitControl {
    /// Decode a UVC 1.0 (26-byte), UVC 1.1 (34-byte), or UVC 1.5 (48-byte) Probe/Commit buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let len = bytes.len();
        if !matches!(
            len,
            PROBE_COMMIT_LEN_1_0 | PROBE_COMMIT_LEN_1_1 | PROBE_COMMIT_LEN_1_5
        ) {
            return Err(CameraError::DecodeError(format!(
                "invalid UVC Probe/Commit wire length {len} (expected 26, 34, or 48)"
            )));
        }

        let mut out = Self {
            bm_hint: read_u16_le(bytes, 0).unwrap_or(0),
            b_format_index: bytes[2],
            b_frame_index: bytes[3],
            dw_frame_interval: read_u32_le(bytes, 4).unwrap_or(0),
            w_key_frame_rate: read_u16_le(bytes, 8).unwrap_or(0),
            w_p_frame_rate: read_u16_le(bytes, 10).unwrap_or(0),
            w_comp_quality: read_u16_le(bytes, 12).unwrap_or(0),
            w_comp_window_size: read_u16_le(bytes, 14).unwrap_or(0),
            w_delay: read_u16_le(bytes, 16).unwrap_or(0),
            dw_max_video_frame_size: read_u32_le(bytes, 18).unwrap_or(0),
            dw_max_payload_transfer_size: read_u32_le(bytes, 22).unwrap_or(0),
            ..Self::default()
        };

        if len >= PROBE_COMMIT_LEN_1_1 {
            out.dw_clock_frequency = read_u32_le(bytes, 26).unwrap_or(0);
            out.bm_framing_info = bytes[30];
            out.b_prefered_version = bytes[31];
            out.b_min_version = bytes[32];
            out.b_max_version = bytes[33];
        }

        if len >= PROBE_COMMIT_LEN_1_5 {
            out.b_usage = bytes[34];
            out.b_bit_depth_luma = bytes[35];
            out.bm_settings = bytes[36];
            out.b_max_number_of_ref_frames_plus_1 = bytes[37];
            out.bm_rate_control_modes = read_u16_le(bytes, 38).unwrap_or(0);
            out.bm_layout_per_stream = read_u64_le(bytes, 40).unwrap_or(0);
        }

        Ok(out)
    }

    /// Encode this control struct into a wire buffer of length `26`, `34`, or `48`.
    pub fn to_bytes(&self, wire_len: usize) -> Result<Vec<u8>> {
        if !matches!(
            wire_len,
            PROBE_COMMIT_LEN_1_0 | PROBE_COMMIT_LEN_1_1 | PROBE_COMMIT_LEN_1_5
        ) {
            return Err(CameraError::DecodeError(format!(
                "invalid UVC Probe/Commit wire length {wire_len} (expected 26, 34, or 48)"
            )));
        }

        let mut buf = Vec::with_capacity(wire_len);
        buf.extend_from_slice(&self.bm_hint.to_le_bytes());
        buf.push(self.b_format_index);
        buf.push(self.b_frame_index);
        buf.extend_from_slice(&self.dw_frame_interval.to_le_bytes());
        buf.extend_from_slice(&self.w_key_frame_rate.to_le_bytes());
        buf.extend_from_slice(&self.w_p_frame_rate.to_le_bytes());
        buf.extend_from_slice(&self.w_comp_quality.to_le_bytes());
        buf.extend_from_slice(&self.w_comp_window_size.to_le_bytes());
        buf.extend_from_slice(&self.w_delay.to_le_bytes());
        buf.extend_from_slice(&self.dw_max_video_frame_size.to_le_bytes());
        buf.extend_from_slice(&self.dw_max_payload_transfer_size.to_le_bytes());

        if wire_len >= PROBE_COMMIT_LEN_1_1 {
            buf.extend_from_slice(&self.dw_clock_frequency.to_le_bytes());
            buf.push(self.bm_framing_info);
            buf.push(self.b_prefered_version);
            buf.push(self.b_min_version);
            buf.push(self.b_max_version);
        }

        if wire_len >= PROBE_COMMIT_LEN_1_5 {
            buf.push(self.b_usage);
            buf.push(self.b_bit_depth_luma);
            buf.push(self.bm_settings);
            buf.push(self.b_max_number_of_ref_frames_plus_1);
            buf.extend_from_slice(&self.bm_rate_control_modes.to_le_bytes());
            buf.extend_from_slice(&self.bm_layout_per_stream.to_le_bytes());
        }

        debug_assert_eq!(buf.len(), wire_len);
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraConfig;
    use crate::negotiate::select_best_mode;

    fn build_interface_desc(num: u8, alt: u8, num_ep: u8, class: u8, subclass: u8) -> Vec<u8> {
        vec![9, USB_DT_INTERFACE, num, alt, num_ep, class, subclass, 0, 0]
    }

    fn build_endpoint_desc(addr: u8, attrs: u8, max_pkt: u16) -> Vec<u8> {
        let mut d = vec![7, USB_DT_ENDPOINT, addr, attrs];
        d.extend_from_slice(&max_pkt.to_le_bytes());
        d.push(1);
        d
    }

    fn build_vc_header(bcd_uvc: u16, clock_hz: u32, vs_ifaces: &[u8]) -> Vec<u8> {
        let len = 12 + vs_ifaces.len();
        let mut d = Vec::with_capacity(len);
        d.push(len as u8);
        d.push(USB_DT_CS_INTERFACE);
        d.push(VC_HEADER);
        d.extend_from_slice(&bcd_uvc.to_le_bytes());
        d.extend_from_slice(&(len as u16).to_le_bytes());
        d.extend_from_slice(&clock_hz.to_le_bytes());
        d.push(vs_ifaces.len() as u8);
        d.extend_from_slice(vs_ifaces);
        d
    }

    fn build_camera_terminal(terminal_id: u8, controls: &[u8]) -> Vec<u8> {
        let len = 15 + controls.len();
        let mut d = vec![
            len as u8,
            USB_DT_CS_INTERFACE,
            VC_INPUT_TERMINAL,
            terminal_id,
        ];
        d.extend_from_slice(&ITT_CAMERA.to_le_bytes());
        d.push(0); // bAssocTerminal
        d.push(0); // iTerminal
        d.extend_from_slice(&0u16.to_le_bytes()); // wObjectiveFocalLengthMin
        d.extend_from_slice(&0u16.to_le_bytes()); // wObjectiveFocalLengthMax
        d.extend_from_slice(&0u16.to_le_bytes()); // wOcularFocalLength
        d.push(controls.len() as u8);
        d.extend_from_slice(controls);
        d
    }

    fn build_processing_unit(unit_id: u8, controls: &[u8]) -> Vec<u8> {
        let len = 9 + controls.len();
        let mut d = vec![
            len as u8,
            USB_DT_CS_INTERFACE,
            VC_PROCESSING_UNIT,
            unit_id,
            1, // bSourceID
            0,
            0, // wMaxMultiplier
            controls.len() as u8,
        ];
        d.extend_from_slice(controls);
        d.push(0); // iProcessing
        d
    }

    fn build_vs_input_header(num_formats: u8, endpoint: u8) -> Vec<u8> {
        vec![
            14,
            USB_DT_CS_INTERFACE,
            VS_INPUT_HEADER,
            num_formats,
            0,
            0, // wTotalLength (filled by device)
            endpoint,
            0, // bmInfo
            3, // bTerminalLink
            0, // bStillCaptureMethod
            0, // bTriggerSupport
            0, // bTriggerUsage
            1, // bControlSize
            0, // bmaControls(0)
        ]
    }

    fn build_vs_format_uncompressed(format_idx: u8, num_frames: u8, guid: [u8; 16]) -> Vec<u8> {
        let mut d = vec![
            27,
            USB_DT_CS_INTERFACE,
            VS_FORMAT_UNCOMPRESSED,
            format_idx,
            num_frames,
        ];
        d.extend_from_slice(&guid);
        d.push(16); // bBitsPerPixel
        d.push(1); // bDefaultFrameIndex
        d.push(0); // bAspectRatioX
        d.push(0); // bAspectRatioY
        d.push(0); // bmInterlaceFlags
        d.push(0); // bCopyProtect
        d
    }

    fn build_vs_format_mjpeg(format_idx: u8, num_frames: u8) -> Vec<u8> {
        vec![
            11,
            USB_DT_CS_INTERFACE,
            VS_FORMAT_MJPEG,
            format_idx,
            num_frames,
            0, // bmFlags
            1, // bDefaultFrameIndex
            0,
            0,
            0,
            0,
        ]
    }

    fn build_vs_frame_discrete(
        subtype: u8,
        frame_idx: u8,
        width: u16,
        height: u16,
        max_buf: u32,
        intervals_100ns: &[u32],
    ) -> Vec<u8> {
        let len = 26 + 4 * intervals_100ns.len();
        let mut d = vec![len as u8, USB_DT_CS_INTERFACE, subtype, frame_idx, 0];
        d.extend_from_slice(&width.to_le_bytes());
        d.extend_from_slice(&height.to_le_bytes());
        d.extend_from_slice(&1_000_000u32.to_le_bytes()); // dwMinBitRate
        d.extend_from_slice(&10_000_000u32.to_le_bytes()); // dwMaxBitRate
        d.extend_from_slice(&max_buf.to_le_bytes());
        d.extend_from_slice(&intervals_100ns[0].to_le_bytes());
        d.push(intervals_100ns.len() as u8);
        for &iv in intervals_100ns {
            d.extend_from_slice(&iv.to_le_bytes());
        }
        d
    }

    #[allow(clippy::too_many_arguments)]
    fn build_vs_frame_continuous(
        subtype: u8,
        frame_idx: u8,
        width: u16,
        height: u16,
        max_buf: u32,
        min_100ns: u32,
        max_100ns: u32,
        step_100ns: u32,
    ) -> Vec<u8> {
        let mut d = vec![38, USB_DT_CS_INTERFACE, subtype, frame_idx, 0];
        d.extend_from_slice(&width.to_le_bytes());
        d.extend_from_slice(&height.to_le_bytes());
        d.extend_from_slice(&1_000_000u32.to_le_bytes());
        d.extend_from_slice(&10_000_000u32.to_le_bytes());
        d.extend_from_slice(&max_buf.to_le_bytes());
        d.extend_from_slice(&min_100ns.to_le_bytes());
        d.push(0); // continuous
        d.extend_from_slice(&min_100ns.to_le_bytes());
        d.extend_from_slice(&max_100ns.to_le_bytes());
        d.extend_from_slice(&step_100ns.to_le_bytes());
        d
    }

    #[test]
    fn parse_uvc_1_1_chain_with_yuyv_nv12_y16_and_mjpeg() {
        let mut raw = Vec::new();
        // VC interface 0
        raw.extend(build_interface_desc(
            0,
            0,
            0,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOCONTROL,
        ));
        raw.extend(build_vc_header(0x0110, 48_000_000, &[1]));
        // CT: bits 1 (AE mode), 3 (exposure), 5 (focus abs), 17 (auto focus)
        let ct_mask: u32 = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 17);
        raw.extend(build_camera_terminal(1, &ct_mask.to_le_bytes()[..3]));
        // PU: D6 (wb temp), D9 (gain), D12 (wb temp auto) per UVC 1.1 Table 3-8
        let pu_mask: u32 = (1 << 6) | (1 << 9) | (1 << 12);
        raw.extend(build_processing_unit(2, &pu_mask.to_le_bytes()[..2]));

        // VS interface 1 (alt 0 with bulk IN endpoint 0x81)
        raw.extend(build_interface_desc(
            1,
            0,
            1,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOSTREAMING,
        ));
        raw.extend(build_vs_input_header(4, 0x81));
        raw.extend(build_vs_format_uncompressed(1, 2, GUID_YUY2));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_UNCOMPRESSED,
            1,
            640,
            480,
            640 * 480 * 2,
            &[333_333, 666_666],
        ));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_UNCOMPRESSED,
            2,
            1280,
            720,
            1280 * 720 * 2,
            &[1_000_000],
        ));
        raw.extend(build_vs_format_uncompressed(2, 1, GUID_NV12));
        raw.extend(build_vs_frame_continuous(
            VS_FRAME_UNCOMPRESSED,
            1,
            1280,
            720,
            1280 * 720 * 3 / 2,
            166_666,
            1_000_000,
            10_000,
        ));
        raw.extend(build_vs_format_uncompressed(3, 1, GUID_Y16));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_UNCOMPRESSED,
            1,
            640,
            512,
            640 * 512 * 2,
            &[333_333],
        ));
        raw.extend(build_vs_format_mjpeg(4, 1));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_MJPEG,
            1,
            1920,
            1080,
            1920 * 1080 * 2,
            &[333_333, 166_666],
        ));
        raw.extend(build_endpoint_desc(0x81, 0x02, 512));

        let parsed = parse_uvc_descriptors(&raw).expect("valid UVC 1.1 descriptors must parse");
        assert_eq!(parsed.bcd_uvc, 0x0110);
        assert_eq!(parsed.probe_commit_wire_len(), PROBE_COMMIT_LEN_1_1);
        assert_eq!(parsed.clock_frequency_hz, 48_000_000);
        assert_eq!(parsed.vc_interface, Some(0));
        assert_eq!(parsed.vs_interface, Some(1));
        assert_eq!(parsed.vs_endpoint_address, Some(0x81));
        assert_eq!(parsed.streaming_endpoints.len(), 1);
        assert_eq!(
            parsed.streaming_endpoints[0].transfer_type,
            UvcEndpointTransferType::Bulk
        );
        assert_eq!(
            parsed.camera_terminal,
            Some(UvcCameraTerminal {
                terminal_id: 1,
                controls_bitmap: ct_mask,
            })
        );
        assert_eq!(
            parsed.processing_unit,
            Some(UvcProcessingUnit {
                unit_id: 2,
                controls_bitmap: pu_mask,
            })
        );
        assert_eq!(parsed.formats.len(), 4);
        assert_eq!(parsed.formats[0].pixel_format, PixelFormat::Yuyv);
        assert_eq!(parsed.formats[1].pixel_format, PixelFormat::Nv12);
        assert_eq!(parsed.formats[2].pixel_format, PixelFormat::Y16);
        assert_eq!(parsed.formats[3].pixel_format, PixelFormat::Mjpeg);

        let modes = parsed.camera_modes();
        assert_eq!(modes.len(), 5);
        assert_eq!(modes[0].pixel_format, PixelFormat::Yuyv);
        assert_eq!((modes[0].width, modes[0].height), (640, 480));
        assert_eq!((modes[0].min_fps, modes[0].max_fps), (15, 30));
        assert_eq!((modes[2].min_fps, modes[2].max_fps), (10, 60));

        // Verify compatibility with crate::negotiate::select_best_mode.
        let (candidates, refs) = parsed.mode_candidates();
        assert_eq!(candidates.len(), 5);
        assert_eq!(refs.len(), 5);

        let cfg = CameraConfig::new().resolution(1920, 1080).fps(60);
        let sel = select_best_mode(&candidates, &cfg, false).expect("negotiate 1080p60 MJPEG");
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1920, 1080, 60));
        assert_eq!(refs[sel.index].format_index, 4);
        assert_eq!(refs[sel.index].frame_index, 1);

        // Explicit Y16 request works while auto-selection skips Y16.
        let y16_cfg = CameraConfig::new()
            .resolution(640, 512)
            .pixel_format(PixelFormat::Y16);
        let sel_y16 = select_best_mode(&candidates, &y16_cfg, false).expect("explicit Y16");
        assert_eq!(sel_y16.pixel_format, PixelFormat::Y16);
        assert_eq!(refs[sel_y16.index].format_index, 3);
    }

    #[test]
    fn parse_uvc_1_5_descriptors_and_reject_malformed_chains() {
        let mut raw = Vec::new();
        raw.extend(build_interface_desc(
            0,
            0,
            0,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOCONTROL,
        ));
        raw.extend(build_vc_header(0x0150, 0, &[1]));
        raw.extend(build_interface_desc(
            1,
            0,
            1,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOSTREAMING,
        ));
        raw.extend(build_vs_input_header(1, 0x82));
        raw.extend(build_vs_format_mjpeg(1, 1));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_MJPEG,
            1,
            1280,
            720,
            1280 * 720,
            &[333_333],
        ));
        raw.extend(build_endpoint_desc(0x82, 0x02, 1024));

        let parsed = parse_uvc_descriptors(&raw).expect("UVC 1.5 parses");
        assert_eq!(parsed.bcd_uvc, 0x0150);
        assert_eq!(parsed.probe_commit_wire_len(), PROBE_COMMIT_LEN_1_5);

        // Zero-length or truncated descriptor must return Err cleanly (never panic/loop).
        assert!(parse_uvc_descriptors(&[0, 0]).is_err());
        assert!(parse_uvc_descriptors(&[1, 0x24]).is_err());
        assert!(parse_uvc_descriptors(&[10, 0x24, 0x01, 0x10]).is_err());
        assert!(parse_uvc_descriptors(&[0x09]).is_err());
    }

    #[test]
    fn probe_commit_roundtrip_uvc_1_0_1_1_and_1_5_and_reject_bad_lengths() {
        let ctrl = ProbeCommitControl {
            bm_hint: 0x0001,
            b_format_index: 2,
            b_frame_index: 3,
            dw_frame_interval: 333_333,
            w_key_frame_rate: 1,
            w_p_frame_rate: 2,
            w_comp_quality: 80,
            w_comp_window_size: 4,
            w_delay: 16,
            dw_max_video_frame_size: 614_400,
            dw_max_payload_transfer_size: 3072,
            dw_clock_frequency: 48_000_000,
            bm_framing_info: 0x03,
            b_prefered_version: 1,
            b_min_version: 1,
            b_max_version: 2,
            b_usage: 0x01,
            b_bit_depth_luma: 2,
            bm_settings: 0x05,
            b_max_number_of_ref_frames_plus_1: 4,
            bm_rate_control_modes: 0x0003,
            bm_layout_per_stream: 0x0102_0304_0506_0708,
        };

        for wire_len in [
            PROBE_COMMIT_LEN_1_0,
            PROBE_COMMIT_LEN_1_1,
            PROBE_COMMIT_LEN_1_5,
        ] {
            let encoded = ctrl.to_bytes(wire_len).expect("encode valid wire length");
            assert_eq!(encoded.len(), wire_len);
            let decoded = ProbeCommitControl::from_bytes(&encoded).expect("decode roundtrip");
            assert_eq!(decoded.bm_hint, ctrl.bm_hint);
            assert_eq!(decoded.b_format_index, ctrl.b_format_index);
            assert_eq!(decoded.b_frame_index, ctrl.b_frame_index);
            assert_eq!(decoded.dw_frame_interval, ctrl.dw_frame_interval);
            assert_eq!(
                decoded.dw_max_video_frame_size,
                ctrl.dw_max_video_frame_size
            );
            assert_eq!(
                decoded.dw_max_payload_transfer_size,
                ctrl.dw_max_payload_transfer_size
            );
            if wire_len >= PROBE_COMMIT_LEN_1_1 {
                assert_eq!(decoded.dw_clock_frequency, ctrl.dw_clock_frequency);
                assert_eq!(decoded.bm_framing_info, ctrl.bm_framing_info);
                assert_eq!(decoded.b_max_version, ctrl.b_max_version);
            } else {
                assert_eq!(decoded.dw_clock_frequency, 0);
            }
            if wire_len >= PROBE_COMMIT_LEN_1_5 {
                assert_eq!(decoded.b_usage, ctrl.b_usage);
                assert_eq!(decoded.bm_layout_per_stream, ctrl.bm_layout_per_stream);
            } else {
                assert_eq!(decoded.bm_layout_per_stream, 0);
            }
        }

        // Invalid wire lengths must be rejected strictly.
        for bad_len in [0usize, 10, 25, 27, 33, 35, 47, 49, 64] {
            assert!(ctrl.to_bytes(bad_len).is_err());
            assert!(ProbeCommitControl::from_bytes(&vec![0u8; bad_len]).is_err());
        }

        // Interval helper sanity checks.
        assert_eq!(fps_to_interval_100ns(30), 333_333);
        assert_eq!(fps_to_interval_100ns(60), 166_666);
        assert_eq!(fps_to_interval_100ns(0), 333_333);
        assert_eq!(fps_to_interval_100ns(u32::MAX), 1);
    }

    #[test]
    fn orbbec_gemini_335_composite_topology_binds_rgb_vs5_to_vc4() {
        let mut raw = Vec::new();
        // Depth / IR group: VC 0 owning VS 1, 2, 3 (all using extension FORMAT_FRAME_BASED 16/17).
        raw.extend(build_interface_desc(
            0,
            0,
            0,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOCONTROL,
        ));
        raw.extend(build_vc_header(0x0150, 30_000_000, &[1, 2, 3]));
        let depth_ct_mask: u32 = 1 << 1;
        let depth_pu_mask: u32 = 1 << 9;
        raw.extend(build_camera_terminal(1, &depth_ct_mask.to_le_bytes()[..3]));
        raw.extend(build_processing_unit(2, &depth_pu_mask.to_le_bytes()[..2]));

        for (vs_iface, ep_addr) in [(1u8, 0x81u8), (2u8, 0x82u8), (3u8, 0x84u8)] {
            raw.extend(build_interface_desc(
                vs_iface,
                0,
                1,
                USB_CLASS_VIDEO,
                USB_SUBCLASS_VIDEOSTREAMING,
            ));
            raw.extend(build_vs_input_header(1, ep_addr));
            // Unknown extension descriptors (FORMAT_FRAME_BASED subtype 16, FRAME_FRAME_BASED subtype 17).
            raw.extend([27, USB_DT_CS_INTERFACE, 16, 1, 1]);
            raw.extend(std::iter::repeat_n(0u8, 22));
            raw.extend([26, USB_DT_CS_INTERFACE, 17, 1, 0]);
            raw.extend(std::iter::repeat_n(0u8, 21));
            raw.extend(build_endpoint_desc(ep_addr, 0x02, 1024));
        }

        // RGB group: VC 4 owning VS 5 (EP 0x83, FORMAT_FRAME_BASED index 1 + FORMAT_MJPEG index 3).
        raw.extend(build_interface_desc(
            4,
            0,
            0,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOCONTROL,
        ));
        raw.extend(build_vc_header(0x0150, 48_000_000, &[5]));
        let rgb_ct_mask: u32 = (1 << 1) | (1 << 3);
        let rgb_pu_mask: u32 = (1 << 6) | (1 << 9);
        raw.extend(build_camera_terminal(10, &rgb_ct_mask.to_le_bytes()[..3]));
        raw.extend(build_processing_unit(20, &rgb_pu_mask.to_le_bytes()[..2]));

        raw.extend(build_interface_desc(
            5,
            0,
            1,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOSTREAMING,
        ));
        raw.extend(build_vs_input_header(2, 0x83));
        // Extension FORMAT_FRAME_BASED (index 1) preceding standard MJPEG (index 3).
        raw.extend([27, USB_DT_CS_INTERFACE, 16, 1, 1]);
        raw.extend(std::iter::repeat_n(0u8, 22));
        raw.extend(build_vs_format_mjpeg(3, 2));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_MJPEG,
            1,
            640,
            480,
            640 * 480 * 2,
            &[333_333],
        ));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_MJPEG,
            2,
            1280,
            720,
            1280 * 720 * 2,
            &[333_333],
        ));
        raw.extend(build_endpoint_desc(0x83, 0x02, 1024));

        let parsed = parse_uvc_descriptors(&raw).expect("composite Orbbec descriptors parse");
        assert_eq!(parsed.vc_groups.len(), 2);

        // VC 0 retains its own terminal/unit metadata and does not get overwritten by VC 4.
        let depth_vc = &parsed.vc_groups[0];
        assert_eq!(depth_vc.vc_interface, 0);
        assert_eq!(depth_vc.vs_interfaces, vec![1, 2, 3]);
        assert_eq!(depth_vc.camera_terminal.unwrap().terminal_id, 1);
        assert_eq!(depth_vc.processing_unit.unwrap().unit_id, 2);

        // VS 5 binds strictly to VC 4 with EP 0x83 and UVC 1.5 (48-byte Probe/Commit).
        let rgb_vc = parsed.vc_group_for_vs(5).expect("VC group for VS 5");
        assert_eq!(rgb_vc.vc_interface, 4);
        assert_eq!(rgb_vc.clock_frequency_hz, 48_000_000);
        assert_eq!(rgb_vc.camera_terminal.unwrap().terminal_id, 10);
        assert_eq!(rgb_vc.processing_unit.unwrap().unit_id, 20);
        assert_eq!(rgb_vc.probe_commit_wire_len(), PROBE_COMMIT_LEN_1_5);

        let vs5 = parsed.streaming_interface(5).expect("VS 5 metadata");
        assert_eq!(vs5.vc_interface, Some(4));
        assert_eq!(vs5.endpoint_address, Some(0x83));

        // Legacy top-level fields point at the primary usable interface (VS 5 / VC 4).
        assert_eq!(parsed.vc_interface, Some(4));
        assert_eq!(parsed.vs_interface, Some(5));
        assert_eq!(parsed.vs_endpoint_address, Some(0x83));
        assert_eq!(parsed.camera_terminal.unwrap().terminal_id, 10);
        assert_eq!(parsed.processing_unit.unwrap().unit_id, 20);

        let (candidates, refs) = parsed.mode_candidates();
        assert_eq!(candidates.len(), 2);
        assert!(candidates
            .iter()
            .all(|c| c.pixel_format == PixelFormat::Mjpeg));
        assert!(refs
            .iter()
            .all(|r| r.vs_interface == Some(5) && r.format_index == 3));
    }

    #[test]
    fn vs_without_vc_header_collection_falls_back_to_preceding_vc() {
        let mut raw = Vec::new();
        raw.extend(build_interface_desc(
            0,
            0,
            0,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOCONTROL,
        ));
        // Empty baInterfaceNr collection (non-standard/legacy firmware).
        raw.extend(build_vc_header(0x0110, 48_000_000, &[]));
        raw.extend(build_camera_terminal(3, &[0x02, 0x00, 0x00]));
        raw.extend(build_interface_desc(
            1,
            0,
            1,
            USB_CLASS_VIDEO,
            USB_SUBCLASS_VIDEOSTREAMING,
        ));
        raw.extend(build_vs_input_header(1, 0x81));
        raw.extend(build_vs_format_mjpeg(1, 1));
        raw.extend(build_vs_frame_discrete(
            VS_FRAME_MJPEG,
            1,
            640,
            480,
            640 * 480,
            &[333_333],
        ));
        raw.extend(build_endpoint_desc(0x81, 0x02, 512));

        let parsed = parse_uvc_descriptors(&raw).expect("legacy fallback parses");
        let vs1 = parsed.streaming_interface(1).expect("VS 1 metadata");
        assert_eq!(vs1.vc_interface, Some(0));
        assert_eq!(vs1.endpoint_address, Some(0x81));
        let vc = parsed.vc_group_for_vs(1).expect("fallback VC group");
        assert_eq!(vc.vc_interface, 0);
        assert_eq!(vc.camera_terminal.unwrap().terminal_id, 3);
    }
}
