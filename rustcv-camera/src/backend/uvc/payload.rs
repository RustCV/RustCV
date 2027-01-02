//! Pure-Rust UVC payload header parser and bounded frame reassembler.
//!
//! Compiled under `#[cfg(any(feature = "uvc", test))]` so default tests, Miri strict-provenance
//! checks, and libFuzzer ASAN harnesses exercise payload reassembly without USB hardware.

use std::collections::VecDeque;

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};

/// UVC payload header `bmHeaderInfo` bit 0: Frame Identifier (toggles on each new frame).
pub const UVC_HEADER_FID: u8 = 1 << 0;
/// UVC payload header `bmHeaderInfo` bit 1: End of Frame.
pub const UVC_HEADER_EOF: u8 = 1 << 1;
/// UVC payload header `bmHeaderInfo` bit 2: Presentation Time Stamp (4 bytes) present.
pub const UVC_HEADER_PTS: u8 = 1 << 2;
/// UVC payload header `bmHeaderInfo` bit 3: Source Clock Reference (6 bytes) present.
pub const UVC_HEADER_SCR: u8 = 1 << 3;
/// UVC payload header `bmHeaderInfo` bit 5: Still Image payload.
pub const UVC_HEADER_STI: u8 = 1 << 5;
/// UVC payload header `bmHeaderInfo` bit 6: Transmission Error flag.
pub const UVC_HEADER_ERR: u8 = 1 << 6;
/// UVC payload header `bmHeaderInfo` bit 7: End of Header.
pub const UVC_HEADER_EOH: u8 = 1 << 7;

/// Parsed UVC payload packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvcPayloadHeader {
    /// Total header length in bytes (`bHeaderLength`).
    pub header_len: usize,
    /// Frame Identifier bit (`0` or `1`).
    pub fid: u8,
    /// End-of-Frame flag.
    pub eof: bool,
    /// Error flag (`ERR`).
    pub error: bool,
    /// Still-image flag (`STI`).
    pub still_image: bool,
    /// 32-bit device Presentation Time Stamp, if `PTS` bit was set.
    pub pts: Option<u32>,
    /// 32-bit Source Clock Reference STC and 11-bit SOF token, if `SCR` bit was set.
    pub scr: Option<(u32, u16)>,
}

/// Completed frame reassembled from one or more UVC payload packets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledUvcFrame {
    /// Reassembled frame payload bytes.
    pub data: Vec<u8>,
    /// 32-bit Presentation Time Stamp from the frame's UVC header, if present.
    pub pts: Option<u32>,
    /// Frame Identifier bit (`0` or `1`) of this frame.
    pub fid: u8,
}

/// Parse a UVC payload header from `packet`, returning `(header, payload_slice)`.
///
/// Validates `bHeaderLength >= 2`, `bHeaderLength <= packet.len()`, and ensures optional
/// `PTS` (4 bytes) and `SCR` (6 bytes) fields fit entirely inside `bHeaderLength`.
pub fn parse_payload_header(packet: &[u8]) -> Result<(UvcPayloadHeader, &[u8])> {
    if packet.len() < 2 {
        return Err(CameraError::DecodeError(format!(
            "UVC payload packet too short ({} < 2 bytes)",
            packet.len()
        )));
    }

    let header_len = usize::from(packet[0]);
    if header_len < 2 || header_len > packet.len() {
        return Err(CameraError::DecodeError(format!(
            "invalid UVC payload bHeaderLength={header_len} for packet of {} bytes",
            packet.len()
        )));
    }

    let flags = packet[1];
    let has_pts = (flags & UVC_HEADER_PTS) != 0;
    let has_scr = (flags & UVC_HEADER_SCR) != 0;
    let required = 2 + if has_pts { 4 } else { 0 } + if has_scr { 6 } else { 0 };
    if header_len < required {
        return Err(CameraError::DecodeError(format!(
            "UVC payload header too short for PTS/SCR flags ({header_len} < {required} bytes)"
        )));
    }

    let mut cursor = 2usize;
    let pts = if has_pts {
        let raw = u32::from_le_bytes([
            packet[cursor],
            packet[cursor + 1],
            packet[cursor + 2],
            packet[cursor + 3],
        ]);
        cursor += 4;
        Some(raw)
    } else {
        None
    };

    let scr = if has_scr {
        let stc = u32::from_le_bytes([
            packet[cursor],
            packet[cursor + 1],
            packet[cursor + 2],
            packet[cursor + 3],
        ]);
        let sof = u16::from_le_bytes([packet[cursor + 4], packet[cursor + 5]]);
        Some((stc, sof))
    } else {
        None
    };

    let header = UvcPayloadHeader {
        header_len,
        fid: flags & UVC_HEADER_FID,
        eof: (flags & UVC_HEADER_EOF) != 0,
        error: (flags & UVC_HEADER_ERR) != 0,
        still_image: (flags & UVC_HEADER_STI) != 0,
        pts,
        scr,
    };
    Ok((header, &packet[header_len..]))
}

/// Stateful UVC frame reassembler enforcing [`FrameDecodeLimits`] byte ceilings.
///
/// Tracks `FID` transitions, `EOF` boundaries, `PTS` timestamps, and `ERR`-flagged frames.
/// Allocations grow fallibly via [`Vec::try_reserve_exact`] and never exceed
/// `limits.max_output_bytes`.
#[derive(Debug)]
pub struct UvcPayloadAssembler {
    max_frame_bytes: usize,
    active_fid: Option<u8>,
    active_pts: Option<u32>,
    active_error: bool,
    drop_counted: bool,
    buf: Vec<u8>,
    ready: VecDeque<AssembledUvcFrame>,
    completed_frames: u64,
    dropped_frames: u64,
    bulk_in_payload: bool,
    bulk_payload_bytes: usize,
    bulk_pending_eof: bool,
    bulk_skip_payload: bool,
}

impl UvcPayloadAssembler {
    /// Create a new payload assembler enforcing `limits.max_output_bytes`.
    pub fn new(limits: FrameDecodeLimits) -> Self {
        Self {
            max_frame_bytes: limits.max_output_bytes,
            active_fid: None,
            active_pts: None,
            active_error: false,
            drop_counted: false,
            buf: Vec::new(),
            ready: VecDeque::new(),
            completed_frames: 0,
            dropped_frames: 0,
            bulk_in_payload: false,
            bulk_payload_bytes: 0,
            bulk_pending_eof: false,
            bulk_skip_payload: false,
        }
    }

    /// Finalize the current Bulk payload transfer, emitting the frame if `EOF` was seen.
    fn finish_bulk_payload(&mut self) {
        if self.bulk_pending_eof {
            self.finish_active_frame();
        } else if self.bulk_skip_payload && self.active_fid.is_none() {
            // A corrupt header before any active FID was tracked tainted the unnamed
            // frame (and already bumped dropped_frames); clear it at payload end so
            // the next valid payload is not silently poisoned.
            self.active_error = false;
            self.drop_counted = false;
        }
        self.bulk_in_payload = false;
        self.bulk_payload_bytes = 0;
        self.bulk_pending_eof = false;
        self.bulk_skip_payload = false;
    }

    /// Finalize the currently buffered frame (if any) when a `FID` flip or `EOF` occurs.
    fn finish_active_frame(&mut self) {
        let Some(fid) = self.active_fid.take() else {
            return;
        };
        let pts = self.active_pts.take();
        if self.active_error {
            if !self.drop_counted {
                self.dropped_frames = self.dropped_frames.saturating_add(1);
            }
            self.buf.clear();
        } else if !self.buf.is_empty() {
            let data = std::mem::take(&mut self.buf);
            // Bound internal queue depth so a caller that never calls `pop_ready` cannot grow
            // memory unboundedly under adversarial packet patterns.
            if self.ready.len() >= 4 {
                self.ready.pop_front();
                self.dropped_frames = self.dropped_frames.saturating_add(1);
            }
            self.ready.push_back(AssembledUvcFrame { data, pts, fid });
            self.completed_frames = self.completed_frames.saturating_add(1);
        }
        self.active_error = false;
        self.drop_counted = false;
    }

    /// Mark the active frame as dropped due to error or ceiling overflow (counted at most once).
    fn taint_active_frame(&mut self) {
        self.active_error = true;
        self.buf.clear();
        if !self.drop_counted {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            self.drop_counted = true;
        }
    }

    /// Feed one USB payload packet and return a completed frame if one finished.
    ///
    /// Empty USB packets (zero-length microframes) are ignored cleanly.
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<Option<AssembledUvcFrame>> {
        if packet.is_empty() {
            return Ok(self.ready.pop_front());
        }

        let (header, payload) = parse_payload_header(packet)?;

        // Detect frame transition on FID flip before applying this packet's flags/payload.
        match self.active_fid {
            Some(prev_fid) if prev_fid != header.fid => {
                self.finish_active_frame();
                self.active_fid = Some(header.fid);
                self.active_pts = header.pts;
            }
            None => {
                self.active_fid = Some(header.fid);
                self.active_pts = header.pts;
            }
            Some(_) => {
                if self.active_pts.is_none() {
                    self.active_pts = header.pts;
                }
            }
        }

        if header.error {
            self.taint_active_frame();
            if header.eof {
                self.finish_active_frame();
            }
            return Ok(self.ready.pop_front());
        }

        if !self.active_error && !payload.is_empty() {
            let new_len = self.buf.len().checked_add(payload.len());
            if new_len.is_none_or(|n| n > self.max_frame_bytes) {
                self.taint_active_frame();
                if header.eof {
                    self.finish_active_frame();
                }
                return Err(CameraError::DecodeError(format!(
                    "UVC frame payload exceeds FrameDecodeLimits max_output_bytes ({})",
                    self.max_frame_bytes
                )));
            }
            let target_len = new_len.unwrap_or(0);
            if self.buf.capacity() < target_len {
                let additional = target_len - self.buf.len();
                self.buf.try_reserve_exact(additional).map_err(|_| {
                    self.taint_active_frame();
                    CameraError::BufferAllocationFailed
                })?;
            }
            self.buf.extend_from_slice(payload);
        }

        if header.eof {
            self.finish_active_frame();
        }

        Ok(self.ready.pop_front())
    }

    /// Feed one USB Bulk-IN transfer buffer according to UVC Bulk payload framing rules.
    ///
    /// Unlike Isochronous packets, a single UVC Bulk payload (bounded by
    /// `max_payload_transfer_size`) may span multiple USB transfers: only the first bytes of a
    /// payload carry a UVC header, while subsequent transfers contain raw headerless continuation
    /// bytes until a short packet (`transfer.len() < chunk_size`), a zero-length packet (ZLP), or
    /// `max_payload_transfer_size` terminates the payload. An `EOF` flag seen in the payload header
    /// is deferred until the payload actually terminates.
    pub fn push_bulk_transfer(
        &mut self,
        transfer: &[u8],
        chunk_size: usize,
        max_payload_transfer_size: Option<usize>,
    ) -> Result<Option<AssembledUvcFrame>> {
        let limit = max_payload_transfer_size.filter(|&n| n > 0);
        if transfer.is_empty() {
            if self.bulk_in_payload {
                self.finish_bulk_payload();
            }
            return Ok(self.ready.pop_front());
        }

        let is_short = chunk_size > 0 && transfer.len() < chunk_size;
        let mut cursor = 0usize;
        let mut first_err: Option<CameraError> = None;

        while cursor < transfer.len() {
            let avail = transfer.len() - cursor;
            if !self.bulk_in_payload {
                let take = limit.map_or(avail, |lim| avail.min(lim));
                let segment = &transfer[cursor..cursor + take];
                let (header, payload) = match parse_payload_header(segment) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        self.taint_active_frame();
                        cursor += take;
                        let ended = limit.is_some_and(|lim| take >= lim)
                            || (cursor == transfer.len() && is_short);
                        if ended {
                            if self.active_fid.is_none() {
                                self.active_error = false;
                                self.drop_counted = false;
                            }
                            self.bulk_in_payload = false;
                            self.bulk_payload_bytes = 0;
                            self.bulk_pending_eof = false;
                            self.bulk_skip_payload = false;
                        } else {
                            self.bulk_in_payload = true;
                            self.bulk_payload_bytes = take;
                            self.bulk_pending_eof = false;
                            self.bulk_skip_payload = true;
                        }
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        continue;
                    }
                };

                match self.active_fid {
                    Some(prev_fid) if prev_fid != header.fid => {
                        self.finish_active_frame();
                        self.active_fid = Some(header.fid);
                        self.active_pts = header.pts;
                    }
                    None => {
                        self.active_fid = Some(header.fid);
                        self.active_pts = header.pts;
                    }
                    Some(_) => {
                        if self.active_pts.is_none() {
                            self.active_pts = header.pts;
                        }
                    }
                }

                let mut skip_rest = false;
                if header.error {
                    self.taint_active_frame();
                } else if !self.active_error && !payload.is_empty() {
                    if let Err(err) = self.append_payload_bytes(payload) {
                        skip_rest = true;
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }

                cursor += take;
                self.bulk_in_payload = true;
                self.bulk_payload_bytes = take;
                self.bulk_pending_eof = header.eof;
                self.bulk_skip_payload = skip_rest;

                let ended = limit.is_some_and(|lim| self.bulk_payload_bytes >= lim)
                    || (cursor == transfer.len() && is_short);
                if ended {
                    self.finish_bulk_payload();
                }
            } else {
                let take = limit.map_or(avail, |lim| {
                    avail.min(lim.saturating_sub(self.bulk_payload_bytes))
                });
                if take == 0 {
                    self.finish_bulk_payload();
                    continue;
                }
                let slice = &transfer[cursor..cursor + take];
                if !self.bulk_skip_payload && !self.active_error && !slice.is_empty() {
                    if let Err(err) = self.append_payload_bytes(slice) {
                        self.bulk_skip_payload = true;
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }

                cursor += take;
                self.bulk_payload_bytes = self.bulk_payload_bytes.saturating_add(take);
                let ended = limit.is_some_and(|lim| self.bulk_payload_bytes >= lim)
                    || (cursor == transfer.len() && is_short);
                if ended {
                    self.finish_bulk_payload();
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(self.ready.pop_front())
    }

    /// Append frame payload bytes while enforcing `max_frame_bytes` and fallible allocation.
    fn append_payload_bytes(&mut self, payload: &[u8]) -> Result<()> {
        let new_len = self.buf.len().checked_add(payload.len());
        if new_len.is_none_or(|n| n > self.max_frame_bytes) {
            self.taint_active_frame();
            return Err(CameraError::DecodeError(format!(
                "UVC frame payload exceeds FrameDecodeLimits max_output_bytes ({})",
                self.max_frame_bytes
            )));
        }
        let target_len = new_len.unwrap_or(0);
        if self.buf.capacity() < target_len {
            let additional = target_len - self.buf.len();
            self.buf.try_reserve_exact(additional).map_err(|_| {
                self.taint_active_frame();
                CameraError::BufferAllocationFailed
            })?;
        }
        self.buf.extend_from_slice(payload);
        Ok(())
    }

    /// Pop any queued completed frame (for example when a FID transition and EOF occur in one packet).
    pub fn pop_ready(&mut self) -> Option<AssembledUvcFrame> {
        self.ready.pop_front()
    }

    /// Reset internal assembly state without changing configured limits or counters.
    pub fn reset(&mut self) {
        self.active_fid = None;
        self.active_pts = None;
        self.active_error = false;
        self.drop_counted = false;
        self.buf.clear();
        self.ready.clear();
        self.bulk_in_payload = false;
        self.bulk_payload_bytes = 0;
        self.bulk_pending_eof = false;
        self.bulk_skip_payload = false;
    }

    /// Total frames dropped due to `ERR` flags or [`FrameDecodeLimits`] byte ceiling overflow.
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Total frames successfully assembled.
    pub const fn completed_frames(&self) -> u64 {
        self.completed_frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_packet(
        flags: u8,
        pts: Option<u32>,
        scr: Option<(u32, u16)>,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut header = vec![0u8, flags | UVC_HEADER_EOH];
        if let Some(p) = pts {
            header[1] |= UVC_HEADER_PTS;
            header.extend_from_slice(&p.to_le_bytes());
        }
        if let Some((stc, sof)) = scr {
            header[1] |= UVC_HEADER_SCR;
            header.extend_from_slice(&stc.to_le_bytes());
            header.extend_from_slice(&sof.to_le_bytes());
        }
        header[0] = header.len() as u8;
        header.extend_from_slice(payload);
        header
    }

    #[test]
    fn reassembles_multi_packet_frame_with_eof_and_pts() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());

        let p1 = make_packet(0, Some(0x1234_5678), Some((0xAABB_CCDD, 0x0123)), b"hello ");
        let p2 = make_packet(UVC_HEADER_EOF, Some(0x1234_5678), None, b"uvc!");

        let (hdr, pl) = parse_payload_header(&p1).expect("valid header");
        assert_eq!(hdr.pts, Some(0x1234_5678));
        assert_eq!(hdr.scr, Some((0xAABB_CCDD, 0x0123)));
        assert_eq!(pl, b"hello ");

        assert!(asm.push_packet(&[]).unwrap().is_none());
        assert!(asm.push_packet(&p1).unwrap().is_none());
        let frame = asm.push_packet(&p2).unwrap().expect("EOF completes frame");
        assert_eq!(frame.data, b"hello uvc!");
        assert_eq!(frame.pts, Some(0x1234_5678));
        assert_eq!(frame.fid, 0);
        assert_eq!(asm.completed_frames(), 1);
        assert_eq!(asm.dropped_frames(), 0);
    }

    #[test]
    fn fid_flip_emits_previous_frame_and_handles_single_packet_next_frame() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());

        let f0_p1 = make_packet(0, Some(100), None, b"AAA");
        let f0_p2 = make_packet(0, None, None, b"BBB");
        // No EOF on f0; next packet flips FID=1 AND sets EOF!
        let f1_only = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, Some(200), None, b"CCC");

        assert!(asm.push_packet(&f0_p1).unwrap().is_none());
        assert!(asm.push_packet(&f0_p2).unwrap().is_none());

        let first = asm
            .push_packet(&f1_only)
            .unwrap()
            .expect("FID flip emits frame 0");
        assert_eq!(first.data, b"AAABBB");
        assert_eq!(first.pts, Some(100));
        assert_eq!(first.fid, 0);

        let second = asm
            .pop_ready()
            .expect("single-packet EOF frame 1 queued cleanly");
        assert_eq!(second.data, b"CCC");
        assert_eq!(second.pts, Some(200));
        assert_eq!(second.fid, 1);
        assert_eq!(asm.completed_frames(), 2);
        assert_eq!(asm.dropped_frames(), 0);
    }

    #[test]
    fn err_flagged_frame_is_dropped_without_corrupting_prior_or_next_frame() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());

        // Frame 0 succeeds.
        let good0 = make_packet(UVC_HEADER_EOF, Some(10), None, b"GOOD0");
        let f0 = asm.push_packet(&good0).unwrap().expect("frame 0");
        assert_eq!(f0.data, b"GOOD0");

        // Frame 1 starts clean then gets ERR on second packet and EOF on third.
        let bad1_a = make_packet(UVC_HEADER_FID, Some(20), None, b"PARTIAL");
        let bad1_err = make_packet(UVC_HEADER_FID | UVC_HEADER_ERR, None, None, b"CORRUPT");
        let bad1_eof = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, None, None, b"TAIL");
        assert!(asm.push_packet(&bad1_a).unwrap().is_none());
        assert!(asm.push_packet(&bad1_err).unwrap().is_none());
        assert!(asm.push_packet(&bad1_eof).unwrap().is_none());
        assert_eq!(asm.dropped_frames(), 1);
        assert_eq!(f0.data, b"GOOD0"); // prior output untouched

        // Frame 2 recovers cleanly.
        let good2 = make_packet(UVC_HEADER_EOF, Some(30), None, b"GOOD2");
        let f2 = asm.push_packet(&good2).unwrap().expect("frame 2 recovers");
        assert_eq!(f2.data, b"GOOD2");
        assert_eq!(f2.pts, Some(30));
        assert_eq!(asm.completed_frames(), 2);
        assert_eq!(asm.dropped_frames(), 1);
    }

    #[test]
    fn enforces_frame_decode_limits_byte_ceiling_and_rejects_malformed_headers() {
        let limits = FrameDecodeLimits::default().with_max_output_bytes(8);
        let mut asm = UvcPayloadAssembler::new(limits);

        let p1 = make_packet(0, None, None, b"12345");
        let p2 = make_packet(UVC_HEADER_EOF, None, None, b"6789"); // total 9 > 8
        assert!(asm.push_packet(&p1).unwrap().is_none());
        assert!(matches!(
            asm.push_packet(&p2),
            Err(CameraError::DecodeError(_))
        ));
        assert_eq!(asm.dropped_frames(), 1);

        // Next frame within ceiling still succeeds.
        let ok = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, None, None, b"12345678");
        let frame = asm.push_packet(&ok).unwrap().expect("within 8 byte cap");
        assert_eq!(frame.data, b"12345678");

        // Malformed headers: truncated, bHeaderLength < 2, bHeaderLength > packet, PTS flag without bytes.
        assert!(parse_payload_header(&[0x01]).is_err());
        assert!(parse_payload_header(&[0x01, 0x00]).is_err());
        assert!(parse_payload_header(&[0x10, 0x00, 0xAA]).is_err());
        assert!(parse_payload_header(&[0x02, UVC_HEADER_PTS]).is_err());
        assert!(
            parse_payload_header(&[0x06, UVC_HEADER_PTS | UVC_HEADER_SCR, 1, 2, 3, 4]).is_err()
        );
    }

    #[test]
    fn bulk_multi_transfer_continuation_reassembles_complete_frame() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let chunk_size = 16usize;

        // Payload 1 (no EOF): 16-byte full chunk starting with 2-byte UVC header + SOI/data.
        let mut urb1 = vec![0x02, UVC_HEADER_EOH, 0xFF, 0xD8];
        urb1.extend_from_slice(&[0xAA; 12]);
        assert_eq!(urb1.len(), chunk_size);

        // Continuation URB 2 (headerless, full chunk): pure JPEG scan bytes.
        let urb2 = vec![0xBB; chunk_size];

        // Short-packet URB 3 (headerless, < chunk_size): ends payload 1.
        let urb3 = vec![0xCC, 0xDD];

        // Final payload 2 (short packet, EOF=1) carrying EOI.
        let urb4 = make_packet(UVC_HEADER_EOF, Some(42), None, &[0xFF, 0xD9]);
        assert!(urb4.len() < chunk_size);

        assert!(asm
            .push_bulk_transfer(&urb1, chunk_size, Some(64))
            .unwrap()
            .is_none());
        assert!(asm
            .push_bulk_transfer(&urb2, chunk_size, Some(64))
            .unwrap()
            .is_none());
        assert!(asm
            .push_bulk_transfer(&urb3, chunk_size, Some(64))
            .unwrap()
            .is_none());
        let frame = asm
            .push_bulk_transfer(&urb4, chunk_size, Some(64))
            .unwrap()
            .expect("EOF completes multi-transfer bulk frame");

        let mut expected = vec![0xFF, 0xD8];
        expected.extend_from_slice(&[0xAA; 12]);
        expected.extend_from_slice(&[0xBB; 16]);
        expected.extend_from_slice(&[0xCC, 0xDD, 0xFF, 0xD9]);
        assert_eq!(frame.data, expected);
        assert_eq!(frame.pts, Some(42));
        assert_eq!(asm.completed_frames(), 1);
        assert_eq!(asm.dropped_frames(), 0);
    }

    #[test]
    fn bulk_early_eof_waits_for_payload_end_before_finishing_frame() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let chunk_size = 16usize;

        // Many USB 3.0 UVC firmwares set EOF=1 in the header of the final multi-URB payload.
        let mut urb1 = vec![0x02, UVC_HEADER_EOH | UVC_HEADER_EOF, 0xFF, 0xD8];
        urb1.extend_from_slice(b"0123456789AB");
        let urb2 = b"CDEFGHIJKLMNOPQR".to_vec(); // full 16-byte continuation
        let urb3 = b"END\xFF\xD9".to_vec(); // short packet terminates payload

        assert!(asm
            .push_bulk_transfer(&urb1, chunk_size, Some(64))
            .unwrap()
            .is_none());
        assert!(asm
            .push_bulk_transfer(&urb2, chunk_size, Some(64))
            .unwrap()
            .is_none());
        let frame = asm
            .push_bulk_transfer(&urb3, chunk_size, Some(64))
            .unwrap()
            .expect("deferred EOF emits complete frame at short packet");

        let mut expected = vec![0xFF, 0xD8];
        expected.extend_from_slice(b"0123456789ABCDEFGHIJKLMNOPQREND\xFF\xD9");
        assert_eq!(frame.data, expected);
    }

    #[test]
    fn bulk_exact_chunk_size_payload_terminated_by_zlp() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let chunk_size = 12usize;

        // Frame 0 fills chunk_size exactly (6-byte PTS header + 6-byte payload < max_payload=64); ZLP ends it.
        let urb1 = make_packet(UVC_HEADER_EOF, Some(1), None, b"123456");
        assert_eq!(urb1.len(), chunk_size);
        assert!(asm
            .push_bulk_transfer(&urb1, chunk_size, Some(64))
            .unwrap()
            .is_none());

        let f0 = asm
            .push_bulk_transfer(&[], chunk_size, Some(64))
            .unwrap()
            .expect("ZLP finalizes exact chunk_size payload");
        assert_eq!(f0.data, b"123456");
        assert_eq!(f0.pts, Some(1));

        // Frame 1 starts with a fresh header cleanly.
        let urb3 = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, Some(2), None, b"OK");
        let f1 = asm
            .push_bulk_transfer(&urb3, chunk_size, Some(64))
            .unwrap()
            .expect("frame 1 parses header cleanly after ZLP");
        assert_eq!(f1.data, b"OK");
        assert_eq!(f1.pts, Some(2));
        assert_eq!(f1.fid, 1);
    }

    #[test]
    fn bulk_coalesced_payloads_split_at_max_payload_transfer_size() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let max_payload = 20usize;
        let chunk_size = 16usize;

        // Payload 1 is exactly max_payload=20 bytes (6-byte PTS header + 14-byte payload):
        // first 16 bytes fill URB 1, last 4 bytes coalesce with Payload 2 in short URB 2 (14 < 16).
        let mut p1 = make_packet(UVC_HEADER_EOF, Some(10), None, b"AAAAAAAAAAAAAA"); // 6 + 14 = 20
        assert_eq!(p1.len(), max_payload);
        let p2 = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, Some(20), None, b"BBBB"); // 6 + 4 = 10

        let urb1 = p1.split_off(16); // urb1 gets tail(4)
        let mut coalesced = urb1;
        coalesced.extend_from_slice(&p2); // 4 + 10 = 14 < chunk_size=16

        assert!(asm
            .push_bulk_transfer(&p1, chunk_size, Some(max_payload))
            .unwrap()
            .is_none());
        let f0 = asm
            .push_bulk_transfer(&coalesced, chunk_size, Some(max_payload))
            .unwrap()
            .expect("coalesced transfer splits payload 1 and emits frame 0");
        assert_eq!(f0.data, b"AAAAAAAAAAAAAA");
        assert_eq!(f0.pts, Some(10));

        let f1 = asm
            .pop_ready()
            .expect("payload 2 in same transfer emits frame 1");
        assert_eq!(f1.data, b"BBBB");
        assert_eq!(f1.pts, Some(20));
        assert_eq!(f1.fid, 1);
    }

    #[test]
    fn bulk_mid_payload_corrupt_header_skips_until_short_packet_and_recovers() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let chunk_size = 12usize;

        // Corrupt full chunk (bHeaderLength=0xFF > len).
        let corrupt = vec![0xFFu8; chunk_size];
        assert!(asm
            .push_bulk_transfer(&corrupt, chunk_size, Some(64))
            .is_err());
        assert_eq!(asm.dropped_frames(), 1);

        // Headerless short tail of the same corrupt payload must be skipped cleanly without error.
        let tail = vec![0x02, 0x00, 0xDE, 0xAD];
        assert!(asm
            .push_bulk_transfer(&tail, chunk_size, Some(64))
            .unwrap()
            .is_none());

        // Next valid short payload (6-byte PTS header + 4-byte payload = 10 < 12) recovers cleanly.
        let good = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, Some(99), None, b"SYNC");
        assert!(good.len() < chunk_size);
        let frame = asm
            .push_bulk_transfer(&good, chunk_size, Some(64))
            .unwrap()
            .expect("valid frame after resync");
        assert_eq!(frame.data, b"SYNC");
        assert_eq!(frame.pts, Some(99));
        assert_eq!(asm.completed_frames(), 1);
        assert_eq!(asm.dropped_frames(), 1);
    }

    #[test]
    fn bulk_continuation_enforces_max_output_bytes_ceiling() {
        let limits = FrameDecodeLimits::default().with_max_output_bytes(8);
        let mut asm = UvcPayloadAssembler::new(limits);
        let chunk_size = 8usize;

        // Header(2) + 6 bytes = 6 payload bytes (within 8).
        let urb1 = make_packet(UVC_HEADER_EOF, None, None, b"123456");
        assert_eq!(urb1.len(), chunk_size);
        assert!(asm
            .push_bulk_transfer(&urb1, chunk_size, Some(64))
            .unwrap()
            .is_none());

        // Continuation adds 3 bytes -> 9 > 8 ceiling; short packet ends payload and drops once.
        assert!(matches!(
            asm.push_bulk_transfer(b"789", chunk_size, Some(64)),
            Err(CameraError::DecodeError(_))
        ));
        assert_eq!(asm.dropped_frames(), 1);

        // Next frame within ceiling succeeds.
        let ok = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, None, None, b"OK");
        let frame = asm
            .push_bulk_transfer(&ok, chunk_size, Some(64))
            .unwrap()
            .expect("recovery frame within 8-byte cap");
        assert_eq!(frame.data, b"OK");
    }

    #[test]
    fn bulk_coalesced_error_still_drains_subsequent_valid_payload() {
        let mut asm = UvcPayloadAssembler::new(FrameDecodeLimits::default());
        let max_payload = 8usize;
        let chunk_size = 32usize;

        // First payload is corrupt (bHeaderLength=0xFF > 8); second valid payload follows immediately.
        let mut coalesced = vec![0xFFu8; max_payload];
        let valid = make_packet(UVC_HEADER_FID | UVC_HEADER_EOF, Some(77), None, b"OK"); // 6 + 2 = 8
        coalesced.extend_from_slice(&valid);
        assert!(coalesced.len() < chunk_size);

        let err = asm.push_bulk_transfer(&coalesced, chunk_size, Some(max_payload));
        assert!(matches!(err, Err(CameraError::DecodeError(_))));
        assert_eq!(asm.dropped_frames(), 1);

        let recovered = asm
            .pop_ready()
            .expect("valid second payload in coalesced transfer must not be dropped");
        assert_eq!(recovered.data, b"OK");
        assert_eq!(recovered.pts, Some(77));
        assert_eq!(asm.completed_frames(), 1);
    }
}
