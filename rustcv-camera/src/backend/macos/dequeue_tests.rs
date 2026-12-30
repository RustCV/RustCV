use super::corevideo_tests::{
    CVPixelBufferLockBaseAddress, CVPixelBufferUnlockBaseAddress, CvPixelBufferGuard,
    K_CV_PIXEL_FORMAT_TYPE_32_BGRA,
};
use super::objc_mock::{objc_getClass, objc_msgSend, sel, Id, Sel, K_CMTIME_INVALID};
use super::runloop_and_staging_tests::{
    avf_camera_ingest_pixel_buffer_for_test, create_started_mock_cam,
};
use super::*;

const PIXEL: [u8; 4] = [0x24, 0x48, 0x6C, 0xFF];

#[derive(Debug, PartialEq, Eq)]
struct FrameInfo {
    len: u32,
    width: u32,
    height: u32,
    sequence: u64,
    timestamp_us: u64,
    exposure_us: u64,
}

const UNTOUCHED: FrameInfo = FrameInfo {
    len: u32::MAX,
    width: u32::MAX,
    height: u32::MAX,
    sequence: u64::MAX,
    timestamp_us: u64::MAX,
    exposure_us: u64::MAX,
};

// Missing argument: 0 = buffer, 1..=3 = length/width/height, 4..=6 = sequence/time/exposure.
fn dequeue(
    cam: *mut sys::AvfCameraOpaque,
    bytes: &mut [u8],
    capacity: u32,
    missing: Option<usize>,
) -> (c_int, FrameInfo) {
    assert!(capacity as usize <= bytes.len());
    let mut out = UNTOUCHED;
    let mut buffer = bytes.as_mut_ptr();
    let mut sizes = [&mut out.len as *mut u32, &mut out.width, &mut out.height];
    let mut metadata = [
        &mut out.sequence as *mut u64,
        &mut out.timestamp_us,
        &mut out.exposure_us,
    ];
    match missing {
        Some(0) => buffer = ptr::null_mut(),
        Some(index @ 1..=3) => sizes[index - 1] = ptr::null_mut(),
        Some(index @ 4..=6) => metadata[index - 4] = ptr::null_mut(),
        None => {}
        _ => panic!("invalid argument index"),
    }
    // SAFETY: cam is live and outputs are writable, except for the selected null argument.
    let rc = unsafe {
        sys::avf_camera_dequeue_timeout(
            cam,
            0,
            buffer,
            capacity,
            sizes[0],
            sizes[1],
            sizes[2],
            metadata[0],
            metadata[1],
            metadata[2],
        )
    };
    (rc, out)
}

#[test]
fn dequeue_rejects_invalid_arguments_and_preserves_complete_frames() {
    let _pool = AutoreleasePool::new();
    let (_fmt, _dev, _session, cam) = create_started_mock_cam(2, 2);
    let pixel = CvPixelBufferGuard::create(2, 2, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
    pixel.populate_bgra_rows(2, 2, |_, _| PIXEL);
    let queue = || {
        // SAFETY: Both handles are live and the CoreVideo lock/unlock callbacks are paired.
        assert_eq!(
            unsafe {
                avf_camera_ingest_pixel_buffer_for_test(
                    cam.as_ptr(),
                    pixel.as_ptr(),
                    123_456,
                    789,
                    CVPixelBufferLockBaseAddress,
                    CVPixelBufferUnlockBaseAddress,
                )
            },
            AVF_OK
        );
    };
    let mut bytes = [0xA5; 20];
    for pending in [false, true] {
        if pending {
            queue();
        }
        let mut cases: Vec<_> = (0..6).map(|missing| (20, Some(missing))).collect();
        if pending {
            cases.extend([0, 4, 15].map(|capacity| (capacity, None)));
        }
        for (capacity, missing) in cases {
            assert_eq!(
                dequeue(cam.as_ptr(), &mut bytes, capacity, missing),
                (AVF_ERR_SESSION, UNTOUCHED),
                "pending={pending}, capacity={capacity}, missing={missing:?}"
            );
            assert_eq!(bytes, [0xA5; 20]);
        }
    }
    // First consume the retained frame; then check extra capacity and optional exposure.
    for (index, (capacity, missing)) in [(16, None), (20, Some(6))].into_iter().enumerate() {
        if index > 0 {
            queue();
        }
        let (rc, out) = dequeue(cam.as_ptr(), &mut bytes, capacity, missing);
        assert_eq!(rc, AVF_OK);
        assert_eq!(
            out,
            FrameInfo {
                len: 16,
                width: 2,
                height: 2,
                sequence: index as u64 + 1,
                timestamp_us: 123_456,
                exposure_us: if missing.is_none() { 789 } else { u64::MAX },
            }
        );
        assert_eq!(&bytes[..16], PIXEL.repeat(4));
        assert_eq!(&bytes[16..], &[0xA5; 4]);
        assert_eq!(
            dequeue(cam.as_ptr(), &mut bytes, 16, None),
            (AVF_ERR_TIMEOUT, UNTOUCHED)
        );
    }
}

#[repr(C)]
struct SampleTiming {
    duration: CMTime,
    presentation: CMTime,
    decode: CMTime,
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    fn CMVideoFormatDescriptionCreateForImageBuffer(
        allocator: *const c_void,
        image: *mut c_void,
        format_out: *mut *mut c_void,
    ) -> i32;
    fn CMSampleBufferCreateForImageBuffer(
        allocator: *const c_void,
        image: *mut c_void,
        data_ready: u8,
        make_data_ready: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
        refcon: *mut c_void,
        format: *mut c_void,
        timing: *const SampleTiming,
        sample_out: *mut *mut c_void,
    ) -> i32;
    fn CMSampleBufferInvalidate(sample: *mut c_void) -> i32;
    fn CMSampleBufferSetDataReady(sample: *mut c_void) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFAutorelease(object: *const c_void) -> *const c_void;
}

// The caller's autorelease pool owns both created CoreMedia objects.
unsafe fn sample_buffer(pixel: &CvPixelBufferGuard, ready: bool) -> *mut c_void {
    let mut format = ptr::null_mut();
    assert_eq!(
        CMVideoFormatDescriptionCreateForImageBuffer(ptr::null(), pixel.as_ptr(), &mut format),
        0
    );
    CFAutorelease(format);
    let timing = SampleTiming {
        duration: CMTime::make(1, 30),
        presentation: CMTime::make(1, 1),
        decode: K_CMTIME_INVALID,
    };
    let mut sample = ptr::null_mut();
    assert_eq!(
        CMSampleBufferCreateForImageBuffer(
            ptr::null(),
            pixel.as_ptr(),
            u8::from(ready),
            None,
            ptr::null_mut(),
            format,
            &timing,
            &mut sample
        ),
        0
    );
    CFAutorelease(sample).cast_mut()
}

// Exercise the actual delegate; the caller's pool releases its temporary instance.
unsafe fn deliver_sample(cam: *mut sys::AvfCameraOpaque, sample: *mut c_void) {
    let send: unsafe extern "C" fn(Id, Sel) -> Id =
        std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
    let set_cam: unsafe extern "C" fn(Id, Sel, *mut sys::AvfCameraOpaque) =
        std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
    let deliver: unsafe extern "C" fn(Id, Sel, Id, *mut c_void, Id) =
        std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
    let class = objc_getClass(c"AvfDelegate".as_ptr());
    assert!(!class.is_null());
    let delegate = send(send(class, sel(c"new")), sel(c"autorelease"));
    set_cam(delegate, sel(c"setCam:"), cam);
    deliver(
        delegate,
        sel(c"captureOutput:didOutputSampleBuffer:fromConnection:"),
        ptr::null_mut(),
        sample,
        ptr::null_mut(),
    );
    set_cam(delegate, sel(c"setCam:"), ptr::null_mut());
}

#[test]
fn delegate_accepts_only_valid_ready_samples() {
    let _pool = AutoreleasePool::new();
    let (_fmt, _dev, _session, cam) = create_started_mock_cam(2, 2);
    let pixel = CvPixelBufferGuard::create(2, 2, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
    pixel.populate_bgra_rows(2, 2, |_, _| PIXEL);
    // SAFETY: The pool owns all samples and delegates; cam and pixel outlive every call.
    unsafe {
        let invalid = sample_buffer(&pixel, true);
        assert_eq!(CMSampleBufferInvalidate(invalid), 0);
        let not_ready = sample_buffer(&pixel, false);
        let mut bytes = [0xA5; 16];
        for sample in [ptr::null_mut(), invalid, not_ready] {
            deliver_sample(cam.as_ptr(), sample);
            assert_eq!(
                dequeue(cam.as_ptr(), &mut bytes, 16, None),
                (AVF_ERR_TIMEOUT, UNTOUCHED)
            );
            assert_eq!(bytes, [0xA5; 16]);
        }
        assert_eq!(CMSampleBufferSetDataReady(not_ready), 0);
        deliver_sample(cam.as_ptr(), not_ready);
        let (rc, out) = dequeue(cam.as_ptr(), &mut bytes, 16, None);
        assert_eq!(rc, AVF_OK);
        assert_eq!(
            (out.len, out.sequence, out.timestamp_us),
            (16, 1, 1_000_000)
        );
        assert_eq!(bytes.as_slice(), PIXEL.repeat(4));
    }
}
