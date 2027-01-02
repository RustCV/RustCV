#![no_main]

use libfuzzer_sys::fuzz_target;
use rustcv::imgcodecs::{imdecode_with_limits, ImageDecodeLimits, ImreadMode};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }

    let mode = match data[0] % 3 {
        0 => ImreadMode::Color,
        1 => ImreadMode::Grayscale,
        _ => ImreadMode::Unchanged,
    };
    let payload = &data[1..];

    let limits = ImageDecodeLimits::default()
        .with_max_dimensions(1024, 1024)
        .with_max_alloc_bytes(4 * 1024 * 1024);

    let _ = imdecode_with_limits(payload, mode, &limits);
});
