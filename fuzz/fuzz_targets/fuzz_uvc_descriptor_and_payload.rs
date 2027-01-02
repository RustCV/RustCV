#![no_main]

use libfuzzer_sys::fuzz_target;
use rustcv_camera::backend::uvc::descriptor::{parse_uvc_descriptors, ProbeCommitControl};
use rustcv_camera::backend::uvc::payload::{parse_payload_header, UvcPayloadAssembler};
use rustcv_camera::FrameDecodeLimits;

fuzz_target!(|data: &[u8]| {
    // 1. Fuzz USB VideoControl / VideoStreaming descriptor parsing & mode extraction.
    if let Ok(desc) = parse_uvc_descriptors(data) {
        let _modes = desc.camera_modes();
        let _wire_len = desc.probe_commit_wire_len();
    }

    // 2. Fuzz UVC 1.0 / 1.1 / 1.5 Probe/Commit wire decode & roundtrip encode.
    if let Ok(ctrl) = ProbeCommitControl::from_bytes(data) {
        let encoded = ctrl
            .to_bytes(data.len())
            .expect("decoded ProbeCommitControl length must re-encode");
        assert_eq!(encoded.as_slice(), data);
    }

    // Also test exact valid slices when data is >= 48 bytes.
    for valid_len in [26usize, 34, 48] {
        if let Some(slice) = data.get(..valid_len) {
            if let Ok(ctrl) = ProbeCommitControl::from_bytes(slice) {
                let encoded = ctrl
                    .to_bytes(valid_len)
                    .expect("valid ProbeCommitControl length must re-encode");
                assert_eq!(encoded.as_slice(), slice);
            }
        }
    }

    // 3. Fuzz UVC payload header parser and multi-packet frame reassembler under tight limits.
    let _ = parse_payload_header(data);

    let limits = FrameDecodeLimits::default()
        .with_max_dimensions(256, 256)
        .with_max_output_bytes(64 * 1024);
    let mut assembler = UvcPayloadAssembler::new(limits);

    // Feed whole buffer as one packet, then slice into variable-length chunks to exercise
    // multi-packet FID/EOF/ERR/PTS/SCR reassembly paths.
    let _ = assembler.push_packet(data);
    while assembler.pop_ready().is_some() {}
    assembler.reset();

    let mut cursor = 0usize;
    let mut packets_fed = 0usize;
    while cursor < data.len() && packets_fed < 64 {
        let chunk_len = usize::from(data[cursor]);
        cursor += 1;
        let end = cursor.saturating_add(chunk_len).min(data.len());
        let packet = &data[cursor..end];
        if let Ok(Some(frame)) = assembler.push_packet(packet) {
            assert!(frame.data.len() <= limits.max_output_bytes);
        }
        while let Some(extra) = assembler.pop_ready() {
            assert!(extra.data.len() <= limits.max_output_bytes);
        }
        cursor = end;
        packets_fed += 1;
    }
});
