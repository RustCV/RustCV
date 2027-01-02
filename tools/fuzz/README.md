# RustCV Fuzzing Harness (`cargo-fuzz` / libFuzzer)

This isolated crate lives under `tools/fuzz/` and is excluded from the root Cargo workspace (`Cargo.toml` `exclude = [..., "tools/fuzz"]`) so `libfuzzer-sys` never affects the workspace `Cargo.lock`, `cargo-deny`, or published crates.

## Targets

- `fuzz_mjpeg_dht_and_decode`: Fuzzes `rustcv_camera::decode::ensure_mjpeg_huffman_tables` and `decode_frame_with_limits` across pixel formats, dimensions, strides, and strict decode limits.
- `fuzz_imgcodecs_imdecode`: Fuzzes `rustcv::imgcodecs::imdecode_with_limits` (PNG, JPEG, BMP, EXIF orientation, progressive/multi-scan caps, PNG `eXIf` chunk caps).
- `fuzz_dlpack_import`: Fuzzes CPU `DLTensor` validation and import (`validate_cpu_dl_tensor`, `mat_view_from_dl_tensor`, `mat_from_dl_tensor_with_max_bytes`) across adversarial shapes, strides, offsets, dtypes, and devices.
- `fuzz_imgproc_ops`: Fuzzes strided `Mat` processing across `resize_into`, `letterbox_into`, `warp_affine_into`, `gaussian_blur_into`, `box_blur_into`, `sobel_into`, `canny_into`, `clahe_into`, `pyr_down_into`, `pyr_up_into`, `equalize_hist_into`, `cvt_color_into` (`BgrToHsv`), `erode_into`/`dilate_into`/`morphology_ex_into`, `connected_components_with_stats_into`, `distance_transform_into`, `find_contours_into` + geometry helpers, `match_template_into`/`min_max_loc`, `find_homography`, `undistort_into`, and `blob_from_image_into`.
- `fuzz_video_container_demux`: Fuzzes pure-Rust in-memory RIFF/AVI (`AviDemuxer`) and ISO BMFF/MP4 (`Mp4Demuxer`) parsing, packet reads (`read_packet_into`), and frame/timestamp seeks under strict `VideoDecodeLimits`.
- `fuzz_uvc_descriptor_and_payload`: Fuzzes pure-Rust UVC 1.1/1.5 descriptor parsing (`parse_uvc_descriptors`), `ProbeCommitControl` wire decode/encode roundtrips, and `UvcPayloadAssembler` packet reassembly under strict `FrameDecodeLimits`.

## Running Locally

Requires a nightly Rust toolchain with `cargo-fuzz` installed (`cargo install cargo-fuzz`):

```bash
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_mjpeg_dht_and_decode -- -max_total_time=60 -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_imgcodecs_imdecode -- -max_total_time=60 -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_dlpack_import -- -max_total_time=60 -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_imgproc_ops -- -max_total_time=60 -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_video_container_demux -- -max_total_time=60 -rss_limit_mb=2048
cargo +nightly fuzz run --fuzz-dir tools/fuzz fuzz_uvc_descriptor_and_payload -- -max_total_time=60 -rss_limit_mb=2048
```
