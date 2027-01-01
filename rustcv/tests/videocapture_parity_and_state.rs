//! Black-box acceptance & regression tests for Issue #38:
//! lifecycle (`is_opened`), `set_resolution` rollback dimension refresh,
//! error-path `Mat` semantics, and `rustcv::VideoCapture` / `rustcv_camera::VideoCapture` parity.

#![cfg(all(feature = "camera", not(target_arch = "wasm32")))]

use std::collections::VecDeque;

use rustcv::{
    CameraBackend, CameraColorRange, CameraColorSpace, CameraConfig, CameraError, Mat, PixelFormat,
    RawFrame, ResolvedConfig, RustCvError, VideoCapture,
};
use rustcv_camera::{Mat as CameraMat, VideoCapture as CameraVideoCapture};

enum DequeueStep {
    BgrFrame {
        width: u32,
        height: u32,
        bgr: [u8; 3],
    },
    BadMjpeg {
        width: u32,
        height: u32,
    },
    Error(CameraError),
}

enum OpenOutcome {
    Negotiate { width: u32, height: u32 },
    Err(CameraError),
}

struct ScriptedBackend {
    open_outcomes: VecDeque<OpenOutcome>,
    dequeue_steps: VecDeque<DequeueStep>,
    width: u32,
    height: u32,
    active_buf: Vec<u8>,
    sequence: u64,
    started: bool,
}

impl ScriptedBackend {
    fn new(open_outcomes: Vec<OpenOutcome>, dequeue_steps: Vec<DequeueStep>) -> Self {
        Self {
            open_outcomes: open_outcomes.into(),
            dequeue_steps: dequeue_steps.into(),
            width: 0,
            height: 0,
            active_buf: Vec::new(),
            sequence: 0,
            started: false,
        }
    }

    fn with_single_open(width: u32, height: u32, dequeue_steps: Vec<DequeueStep>) -> Self {
        Self::new(
            vec![OpenOutcome::Negotiate { width, height }],
            dequeue_steps,
        )
    }
}

impl CameraBackend for ScriptedBackend {
    fn open(
        &mut self,
        _device: &str,
        config: &CameraConfig,
    ) -> std::result::Result<ResolvedConfig, CameraError> {
        let outcome = self
            .open_outcomes
            .pop_front()
            .unwrap_or(OpenOutcome::Negotiate {
                width: config.requested_width().unwrap_or(640),
                height: config.requested_height().unwrap_or(480),
            });
        match outcome {
            OpenOutcome::Negotiate { width, height } => {
                self.width = width;
                self.height = height;
                Ok(ResolvedConfig {
                    width,
                    height,
                    fps: config.target_fps().unwrap_or(30),
                    pixel_format: PixelFormat::Bgr24,
                    buffer_count: config.requested_buffer_count(),
                })
            }
            OpenOutcome::Err(err) => Err(err),
        }
    }

    fn start(&mut self) -> std::result::Result<(), CameraError> {
        self.started = true;
        Ok(())
    }

    fn stop(&mut self) -> std::result::Result<(), CameraError> {
        self.started = false;
        Ok(())
    }

    fn dequeue(&mut self) -> std::result::Result<RawFrame<'_>, CameraError> {
        if !self.started {
            return Err(CameraError::StreamNotStarted);
        }
        let step = self
            .dequeue_steps
            .pop_front()
            .unwrap_or(DequeueStep::Error(CameraError::EndOfStream));
        match step {
            DequeueStep::BgrFrame { width, height, bgr } => {
                let len = (width as usize) * (height as usize) * 3;
                self.active_buf.resize(len, 0);
                let (chunks, _) = self.active_buf.as_chunks_mut::<3>();
                for px in chunks {
                    *px = bgr;
                }
                self.sequence += 1;
                Ok(RawFrame {
                    index: 0,
                    data: &self.active_buf,
                    width,
                    height,
                    stride: (width as usize) * 3,
                    pixel_format: PixelFormat::Bgr24,
                    sequence: self.sequence,
                    sensor_timestamp_us: self.sequence * 33_333,
                    host_arrival_timestamp_us: self.sequence * 33_333,
                    clock_domain: rustcv::ClockDomain::Monotonic,
                    color_space: CameraColorSpace::Srgb,
                    color_range: CameraColorRange::Full,
                    metadata: None,
                })
            }
            DequeueStep::BadMjpeg { width, height } => {
                self.active_buf = vec![0x00, 0x11, 0x22, 0x33];
                self.sequence += 1;
                Ok(RawFrame {
                    index: 0,
                    data: &self.active_buf,
                    width,
                    height,
                    stride: 0,
                    pixel_format: PixelFormat::Mjpeg,
                    sequence: self.sequence,
                    sensor_timestamp_us: self.sequence * 33_333,
                    host_arrival_timestamp_us: self.sequence * 33_333,
                    clock_domain: rustcv::ClockDomain::Monotonic,
                    color_space: CameraColorSpace::Srgb,
                    color_range: CameraColorRange::Full,
                    metadata: None,
                })
            }
            DequeueStep::Error(err) => Err(err),
        }
    }
}

fn default_cfg() -> CameraConfig {
    CameraConfig::new().resolution(64, 48).fps(30)
}

#[test]
fn resolution_changes_preserve_release_and_end_of_stream_on_both_wrappers() {
    for end_of_stream in [false, true] {
        for fail_open in [false, true] {
            let backend = || {
                let change = if fail_open {
                    OpenOutcome::Err(CameraError::ResolutionNotSupported(32, 24))
                } else {
                    OpenOutcome::Negotiate {
                        width: 32,
                        height: 24,
                    }
                };
                ScriptedBackend::new(
                    vec![
                        OpenOutcome::Negotiate {
                            width: 64,
                            height: 48,
                        },
                        change,
                        OpenOutcome::Negotiate {
                            width: 64,
                            height: 48,
                        },
                    ],
                    vec![DequeueStep::Error(CameraError::EndOfStream)],
                )
            };
            let mut cap = VideoCapture::from_backend(backend(), "facade", default_cfg()).unwrap();
            let mut camera_cap =
                CameraVideoCapture::from_backend(backend(), "camera", default_cfg()).unwrap();
            if end_of_stream {
                assert!(!cap.read(&mut Mat::empty()).unwrap());
                assert!(!camera_cap.read(&mut CameraMat::new()).unwrap());
            } else {
                cap.release();
                camera_cap.release();
            }
            assert!(!cap.is_opened());
            assert!(!camera_cap.is_opened());

            let facade_result = cap.set_resolution(32, 24);
            if end_of_stream {
                assert_eq!(facade_result.is_err(), fail_open);
            } else {
                // The facade releases the whole source; the camera wrapper retains it.
                assert!(matches!(
                    facade_result,
                    Err(RustCvError::Camera(CameraError::StreamNotStarted))
                ));
            }
            assert_eq!(camera_cap.set_resolution(32, 24).is_err(), fail_open);
            assert!(!cap.is_opened());
            assert!(!camera_cap.is_opened());
            let expected = if fail_open { (64, 48) } else { (32, 24) };
            let facade_expected = if end_of_stream { expected } else { (0, 0) };
            assert_eq!((cap.width(), cap.height()), facade_expected);
            assert_eq!((camera_cap.width(), camera_cap.height()), expected);
            assert!(matches!(
                camera_cap.read(&mut CameraMat::new()),
                Err(CameraError::StreamNotStarted)
            ));
        }
    }
}

#[test]
fn videocapture_is_opened_transitions_to_false_on_eos_disconnect_and_failed_rollback() {
    // 1. EndOfStream: read() returns Ok(false) and is_opened() becomes false on both wrappers.
    {
        let mut cap = VideoCapture::from_backend(
            ScriptedBackend::with_single_open(
                64,
                48,
                vec![
                    DequeueStep::BgrFrame {
                        width: 64,
                        height: 48,
                        bgr: [1, 2, 3],
                    },
                    DequeueStep::Error(CameraError::EndOfStream),
                ],
            ),
            "eos-rustcv",
            default_cfg(),
        )
        .unwrap();
        let mut cam_cap = CameraVideoCapture::from_backend(
            ScriptedBackend::with_single_open(
                64,
                48,
                vec![
                    DequeueStep::BgrFrame {
                        width: 64,
                        height: 48,
                        bgr: [1, 2, 3],
                    },
                    DequeueStep::Error(CameraError::EndOfStream),
                ],
            ),
            "eos-cam",
            default_cfg(),
        )
        .unwrap();

        let mut mat = Mat::empty();
        let mut cam_mat = CameraMat::new();
        assert!(cap.is_opened());
        assert!(cam_cap.is_opened());

        assert!(cap.read(&mut mat).unwrap());
        assert!(cam_cap.read(&mut cam_mat).unwrap());
        assert!(cap.is_opened());
        assert!(cam_cap.is_opened());

        assert!(!cap.read(&mut mat).unwrap());
        assert!(!cam_cap.read(&mut cam_mat).unwrap());
        assert!(
            !cap.is_opened(),
            "rustcv::VideoCapture::is_opened() must be false after EOS"
        );
        assert!(
            !cam_cap.is_opened(),
            "rustcv_camera::VideoCapture::is_opened() must be false after EOS"
        );
    }

    // 2. Fatal read errors (Disconnected & StreamNotStarted): is_opened() becomes false on both.
    let fatal_errors: [fn() -> CameraError; 2] = [
        || CameraError::Disconnected("usb unplugged".to_string()),
        || CameraError::StreamNotStarted,
    ];
    for make_err in fatal_errors {
        let mut cap = VideoCapture::from_backend(
            ScriptedBackend::with_single_open(64, 48, vec![DequeueStep::Error(make_err())]),
            "fatal-rustcv",
            default_cfg(),
        )
        .unwrap();
        let mut cam_cap = CameraVideoCapture::from_backend(
            ScriptedBackend::with_single_open(64, 48, vec![DequeueStep::Error(make_err())]),
            "fatal-cam",
            default_cfg(),
        )
        .unwrap();

        let mut mat = Mat::empty();
        let mut cam_mat = CameraMat::new();
        assert!(cap.is_opened());
        assert!(cam_cap.is_opened());

        assert!(cap.read(&mut mat).is_err());
        assert!(cam_cap.read(&mut cam_mat).is_err());
        assert!(
            !cap.is_opened(),
            "rustcv::VideoCapture::is_opened() must become false on fatal stream error"
        );
        assert!(
            !cam_cap.is_opened(),
            "rustcv_camera::VideoCapture::is_opened() must become false on fatal stream error"
        );
    }

    // 3. Failed set_resolution() rollback: is_opened() becomes false on both wrappers.
    {
        let make_rollback_fail_backend = || {
            ScriptedBackend::new(
                vec![
                    OpenOutcome::Negotiate {
                        width: 64,
                        height: 48,
                    },
                    OpenOutcome::Err(CameraError::ResolutionNotSupported(1920, 1080)),
                    OpenOutcome::Err(CameraError::DeviceBusy),
                ],
                vec![],
            )
        };

        let mut cap =
            VideoCapture::from_backend(make_rollback_fail_backend(), "rb-rustcv", default_cfg())
                .unwrap();
        let mut cam_cap =
            CameraVideoCapture::from_backend(make_rollback_fail_backend(), "rb-cam", default_cfg())
                .unwrap();

        assert!(cap.is_opened());
        assert!(cam_cap.is_opened());

        let err = cap.set_resolution(1920, 1080).unwrap_err();
        assert!(matches!(
            err,
            RustCvError::Camera(CameraError::Disconnected(_))
        ));
        let cam_err = cam_cap.set_resolution(1920, 1080).unwrap_err();
        assert!(matches!(cam_err, CameraError::Disconnected(_)));

        assert!(
            !cap.is_opened(),
            "rustcv::VideoCapture::is_opened() must be false after failed rollback"
        );
        assert!(
            !cam_cap.is_opened(),
            "rustcv_camera::VideoCapture::is_opened() must be false after failed rollback"
        );
    }
}

#[test]
fn videocapture_set_resolution_refreshes_dimensions_even_on_rollback_error() {
    let backend = ScriptedBackend::new(
        vec![
            OpenOutcome::Negotiate {
                width: 640,
                height: 480,
            },
            OpenOutcome::Err(CameraError::ResolutionNotSupported(1920, 1080)),
            OpenOutcome::Negotiate {
                width: 800,
                height: 600,
            },
        ],
        vec![DequeueStep::BadMjpeg {
            width: 320,
            height: 240,
        }],
    );

    let mut cap = VideoCapture::from_backend(
        backend,
        "rb-dims",
        CameraConfig::new().resolution(640, 480).fps(30),
    )
    .unwrap();
    assert!(cap.is_opened());
    assert_eq!((cap.get_width(), cap.get_height()), (640, 480));
    assert_eq!((cap.width(), cap.height()), (640, 480));

    let err = cap.set_resolution(1920, 1080).unwrap_err();
    assert!(matches!(
        err,
        RustCvError::Camera(CameraError::ResolutionNotSupported(1920, 1080))
    ));

    // Rollback succeeded at 800x600: wrapper remains opened and refreshes all dimension getters.
    assert!(cap.is_opened());
    assert_eq!((cap.get_width(), cap.get_height()), (800, 600));
    assert_eq!((cap.width(), cap.height()), (800, 600));

    // Mid-stream resolution change followed by DecodeError must also sync cached dimensions.
    let mut mat = Mat::empty();
    let decode_err = cap.read(&mut mat).unwrap_err();
    assert!(matches!(
        decode_err,
        RustCvError::Camera(CameraError::DecodeError(_))
    ));
    assert!(cap.is_opened());
    assert_eq!((cap.get_width(), cap.get_height()), (320, 240));
    assert_eq!((cap.width(), cap.height()), (320, 240));
}

#[test]
fn videocapture_read_error_clears_data_len_preserving_capacity_and_release_parity() {
    // 1. rustcv::VideoCapture clears mat.data len (preserving allocation capacity/ptr) on errors.
    let mut cap = VideoCapture::from_backend(
        ScriptedBackend::with_single_open(
            64,
            48,
            vec![
                DequeueStep::BgrFrame {
                    width: 64,
                    height: 48,
                    bgr: [10, 20, 30],
                },
                DequeueStep::Error(CameraError::Timeout),
                DequeueStep::BgrFrame {
                    width: 64,
                    height: 48,
                    bgr: [40, 50, 60],
                },
                DequeueStep::BadMjpeg {
                    width: 64,
                    height: 48,
                },
            ],
        ),
        "err-clear-rustcv",
        default_cfg(),
    )
    .unwrap();

    let mut mat = Mat::empty();
    assert!(cap.read(&mut mat).unwrap());
    assert!(!mat.is_empty());
    assert!(!mat.data.is_empty());
    let orig_ptr = mat.data.as_ptr();
    let orig_cap = mat.data.capacity();
    assert!(orig_cap >= 64 * 48 * 3);

    // Transient Timeout clears mat metadata AND mat.data.len() == 0, while keeping capacity & ptr.
    assert!(matches!(
        cap.read(&mut mat),
        Err(RustCvError::Camera(CameraError::Timeout))
    ));
    assert!(cap.is_opened());
    assert!(mat.is_empty());
    assert!(
        mat.data.is_empty(),
        "mat.data.len() must be 0 after read error"
    );
    assert!(mat.data.capacity() >= orig_cap);
    assert_eq!(mat.data.as_ptr(), orig_ptr);

    // Next valid frame reuses the exact same heap allocation without reallocation.
    assert!(cap.read(&mut mat).unwrap());
    assert_eq!(mat.data.as_ptr(), orig_ptr);
    assert!(!mat.is_empty());
    assert_eq!(mat.data.len(), 64 * 48 * 3);

    // DecodeError also clears mat metadata and mat.data.len() while preserving capacity & ptr.
    assert!(matches!(
        cap.read(&mut mat),
        Err(RustCvError::Camera(CameraError::DecodeError(_)))
    ));
    assert!(cap.is_opened());
    assert!(mat.is_empty());
    assert!(
        mat.data.is_empty(),
        "mat.data.len() must be 0 after decode error"
    );
    assert!(mat.data.capacity() >= orig_cap);
    assert_eq!(mat.data.as_ptr(), orig_ptr);

    cap.release();
    assert!(!cap.is_opened());
    assert_eq!((cap.get_width(), cap.get_height()), (0, 0));
    assert_eq!((cap.width(), cap.height()), (0, 0));

    // 2. rustcv_camera::VideoCapture preserves prior valid Mat on transient Timeout / DecodeError
    //    and transitions is_opened() to false immediately on release().
    let mut cam_cap = CameraVideoCapture::from_backend(
        ScriptedBackend::with_single_open(
            64,
            48,
            vec![
                DequeueStep::BgrFrame {
                    width: 64,
                    height: 48,
                    bgr: [10, 20, 30],
                },
                DequeueStep::Error(CameraError::Timeout),
                DequeueStep::BadMjpeg {
                    width: 64,
                    height: 48,
                },
            ],
        ),
        "err-preserve-cam",
        default_cfg(),
    )
    .unwrap();

    let mut cam_mat = CameraMat::new();
    assert!(cam_cap.read(&mut cam_mat).unwrap());
    assert_eq!(
        (cam_mat.rows(), cam_mat.cols(), cam_mat.channels()),
        (48, 64, 3)
    );
    let cam_ptr = cam_mat.data().as_ptr();
    let cam_snapshot = cam_mat.data().to_vec();

    // Transient Timeout preserves prior valid frame in cam_mat.
    assert!(matches!(
        cam_cap.read(&mut cam_mat),
        Err(CameraError::Timeout)
    ));
    assert!(cam_cap.is_opened());
    assert_eq!(
        (cam_mat.rows(), cam_mat.cols(), cam_mat.channels()),
        (48, 64, 3)
    );
    assert_eq!(cam_mat.data().as_ptr(), cam_ptr);
    assert_eq!(cam_mat.data(), cam_snapshot.as_slice());

    // Transient DecodeError also preserves prior valid frame in cam_mat.
    assert!(matches!(
        cam_cap.read(&mut cam_mat),
        Err(CameraError::DecodeError(_))
    ));
    assert!(cam_cap.is_opened());
    assert_eq!(
        (cam_mat.rows(), cam_mat.cols(), cam_mat.channels()),
        (48, 64, 3)
    );
    assert_eq!(cam_mat.data().as_ptr(), cam_ptr);
    assert_eq!(cam_mat.data(), cam_snapshot.as_slice());

    cam_cap.release();
    assert!(
        !cam_cap.is_opened(),
        "rustcv_camera::VideoCapture::release() must make is_opened() false"
    );
}
