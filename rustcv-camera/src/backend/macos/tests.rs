use super::*;
use crate::FrameDecodeLimits;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;
use std::sync::OnceLock;

const AVF_ERR_SESSION: c_int = -3;

#[path = "dequeue_tests.rs"]
mod dequeue_validation_tests;

// ─── Internal Issue #18 FFI helpers (implemented in bridge.m) ────────────────

extern "C" {
    fn avf_apply_session_preset_fallback(
        session_ptr: *mut c_void,
        width: u32,
        height: u32,
    ) -> c_int;

    fn avf_configure_device_format(
        device_ptr: *mut c_void,
        best_format_ptr: *mut c_void,
        has_duration: c_int,
        duration_value: i64,
        duration_timescale: i32,
        max_fps_mode: c_int,
        requested_fps: u32,
        best_clamped_fps: f64,
        out_config_lock_held: *mut c_int,
        out_negotiated_fps: *mut u32,
    ) -> c_int;
}

// ─── Part 1: FFI Boundary & Lifecycle Tests ──────────────────────────────────

#[test]
fn explicit_non_bgra32_pixel_format_is_rejected_without_opening_hardware() {
    let mut backend = AvfBackend::new();
    for unsupported in [PixelFormat::Yuyv, PixelFormat::Mjpeg, PixelFormat::Nv12] {
        let cfg = CameraConfig::new()
            .resolution(640, 480)
            .fps(30)
            .pixel_format(unsupported);
        let err = backend.open("0", &cfg).unwrap_err();
        assert!(
            matches!(err, CameraError::FormatNotSupported),
            "expected FormatNotSupported for {unsupported:?}, got {err:?}"
        );
    }
}

#[test]
fn avf_camera_open_by_id_rejects_invalid_dimensions_and_null_device_id() {
    let cases: [(*const c_char, c_uint, c_uint, &str); 7] = [
        (ptr::null(), 640, 480, "null device_id"),
        (c"0".as_ptr(), 0, 480, "zero width"),
        (c"0".as_ptr(), 640, 0, "zero height"),
        (c"0".as_ptr(), 0, 0, "zero width and height"),
        (
            c"0".as_ptr(),
            65_536,
            65_536,
            "overflow 65536x65536x4 > u32::MAX",
        ),
        (
            c"0".as_ptr(),
            u32::MAX,
            2,
            "overflow u32::MAX x 2 x 4 > u32::MAX",
        ),
        (
            c"0".as_ptr(),
            2_147_529_989,
            2_147_437_308,
            "u64 wraparound 2147529989 x 2147437308 x 4",
        ),
    ];

    for (device_id, w, h, label) in cases {
        let mut actual_w: c_uint = 0;
        let mut actual_h: c_uint = 0;
        let mut actual_fps: c_uint = 0;
        let mut cam: *mut sys::AvfCameraOpaque = ptr::null_mut();

        // SAFETY: Output pointers are valid stack locals; `device_id` is either null or static C string.
        let rc = unsafe {
            sys::avf_camera_open_by_id(
                device_id,
                w,
                h,
                30,
                u32::MAX,
                u32::MAX,
                u64::MAX,
                &mut actual_w,
                &mut actual_h,
                &mut actual_fps,
                &mut cam,
            )
        };
        assert_eq!(rc, AVF_ERR_SESSION, "expected AVF_ERR_SESSION for {label}");
        assert!(cam.is_null(), "cam must remain null for {label}");
    }
}

#[test]
fn avf_backend_open_validates_limits_before_device_lookup() {
    let limits = FrameDecodeLimits::default();
    let dimensions = limits.with_max_dimensions(320, 240);
    let bytes = 640 * 480 * 3;
    for (explicit_resolution, limits, rejected) in [
        (false, dimensions, true),
        (true, dimensions, true),
        (true, limits.with_max_output_bytes(bytes - 1), true),
        (true, limits.with_max_output_bytes(bytes), false),
    ] {
        let mut config = CameraConfig::new().decode_limits(limits);
        if explicit_resolution {
            config = config.resolution(640, 480);
        }
        let err = AvfBackend::new()
            .open("nonexistent-device-for-limit-test", &config)
            .unwrap_err();
        assert!(
            matches!(
                (&err, rejected),
                (CameraError::DecodeError(_), true) | (CameraError::DeviceNotFound(_), false)
            ),
            "rejected={rejected}: {err:?}"
        );
    }
}

#[test]
fn bgra_limit_validation_enforces_bounds_and_bridge_ceiling() {
    let limits = FrameDecodeLimits::default();
    let exact = limits
        .with_max_dimensions(640, 480)
        .with_max_output_bytes(640 * 480 * 3);
    let short = exact.with_max_output_bytes(exact.max_output_bytes - 1);
    let bgra_budget = limits.with_max_output_bytes(640 * 480 * 4);
    let unbounded = FrameDecodeLimits {
        max_width: u32::MAX,
        max_height: u32::MAX,
        max_output_bytes: usize::MAX,
    };
    let bridge_max = u32::MAX / 4;
    for ((w, h), limits, valid) in [
        ((640, 480), limits, true),
        ((0, 480), limits, false),
        ((640, 0), limits, false),
        ((limits.max_width + 1, 1), limits, false),
        ((1, limits.max_height + 1), limits, false),
        ((640, 480), exact, true),
        ((640, 480), short, false),
        ((640, 480), bgra_budget, true),
        ((bridge_max, 1), unbounded, true),
        ((bridge_max + 1, 1), unbounded, false),
        ((u32::MAX, u32::MAX), unbounded, false),
    ] {
        let result = validate_bgra_dimensions(w, h, limits);
        if valid {
            assert_eq!(result.unwrap(), w as usize * h as usize * 4);
        } else {
            assert!(
                matches!(result, Err(CameraError::DecodeError(_))),
                "{w}x{h}: {result:?}"
            );
        }
    }
}

#[test]
fn avf_camera_open_by_id_rejects_limits_before_device_lookup() {
    for (max_w, max_h, bytes) in [
        (320, 240, u64::MAX),
        (u32::MAX, u32::MAX, 640 * 480 * 4 - 1),
    ] {
        let (mut w, mut h) = (0, 0);
        let mut cam = ptr::null_mut();
        // SAFETY: Valid C string and output pointers; FPS output is optional.
        let rc = unsafe {
            sys::avf_camera_open_by_id(
                c"nonexistent-device-for-limit-test".as_ptr(),
                640,
                480,
                30,
                max_w,
                max_h,
                bytes,
                &mut w,
                &mut h,
                ptr::null_mut(),
                &mut cam,
            )
        };
        assert_eq!(rc, AVF_ERR_LIMIT);
        assert!(cam.is_null());
    }
}

#[test]
fn avf_backend_and_ffi_reject_nonexistent_and_interior_nul_devices() {
    let mut backend = AvfBackend::new();
    let cfg = CameraConfig::new().resolution(640, 480).fps(30);

    // Interior NUL is rejected before any AVFoundation call.
    let err = backend.open("bad\0device", &cfg).unwrap_err();
    assert!(
        matches!(err, CameraError::DeviceNotFound(_)),
        "expected DeviceNotFound for interior NUL, got {err:?}"
    );

    for bad_id in ["nonexistent-unique-id-9999", "999999", ""] {
        let err = backend.open(bad_id, &cfg).unwrap_err();
        assert!(
            matches!(
                err,
                CameraError::DeviceNotFound(_) | CameraError::PermissionDenied(_)
            ),
            "expected DeviceNotFound or PermissionDenied for '{bad_id}', got {err:?}"
        );

        let c_id = CString::new(bad_id).expect("no interior NUL");
        let mut actual_w: c_uint = 0;
        let mut actual_h: c_uint = 0;
        let mut actual_fps: c_uint = 0;
        let mut cam: *mut sys::AvfCameraOpaque = ptr::null_mut();
        // SAFETY: All out-pointers are valid stack locals and `c_id` is NUL-terminated.
        let rc = unsafe {
            sys::avf_camera_open_by_id(
                c_id.as_ptr(),
                640,
                480,
                30,
                u32::MAX,
                u32::MAX,
                u64::MAX,
                &mut actual_w,
                &mut actual_h,
                &mut actual_fps,
                &mut cam,
            )
        };
        assert!(
            rc == AVF_ERR_DEVICE_NOT_FOUND || rc == AVF_ERR_PERMISSION,
            "expected AVF_ERR_DEVICE_NOT_FOUND or AVF_ERR_PERMISSION for '{bad_id}', got {rc}"
        );
        assert!(cam.is_null());
    }
}

#[test]
fn avf_list_devices_null_and_permission_queries_are_safe() {
    // SAFETY: Passing NULL explicitly exercises the defensive guard in `avf_list_devices`.
    assert_eq!(
        unsafe { sys::avf_list_devices(ptr::null_mut()) },
        AVF_ERR_SESSION
    );
    // SAFETY: `avf_free_device_list(NULL)` must be a safe no-op.
    unsafe { sys::avf_free_device_list(ptr::null_mut()) };

    let mut empty = sys::AvfDeviceList {
        devices: ptr::null_mut(),
        count: 0,
    };
    // SAFETY: Freeing an empty `AvfDeviceList` must be a safe no-op.
    unsafe { sys::avf_free_device_list(&mut empty) };

    let _perm = permission_status();
    let _ = list_devices();
}

#[test]
fn avf_request_permission_timeout_returns_promptly_with_valid_status() {
    use std::time::Instant;

    let valid_codes = [
        AVF_PERM_GRANTED,
        AVF_PERM_DENIED,
        AVF_PERM_NOT_DETERMINED,
        AVF_PERM_RESTRICTED,
    ];

    let start_zero = Instant::now();
    // SAFETY: `avf_request_permission_timeout` is thread-safe and returns immediately for 0 ms.
    let rc_zero = unsafe { sys::avf_request_permission_timeout(0) };
    let elapsed_zero = start_zero.elapsed();
    assert!(
        valid_codes.contains(&rc_zero),
        "expected valid AVF_PERM_* code for timeout 0, got {rc_zero}"
    );
    assert!(
        elapsed_zero < Duration::from_secs(5),
        "avf_request_permission_timeout(0) took too long: {elapsed_zero:?}"
    );

    let start_short = Instant::now();
    // SAFETY: `avf_request_permission_timeout` uses a bounded dispatch semaphore wait (50 ms).
    let rc_short = unsafe { sys::avf_request_permission_timeout(50) };
    let elapsed_short = start_short.elapsed();
    assert!(
        valid_codes.contains(&rc_short),
        "expected valid AVF_PERM_* code for timeout 50, got {rc_short}"
    );
    assert!(
        elapsed_short < Duration::from_secs(5),
        "avf_request_permission_timeout(50) took too long: {elapsed_short:?}"
    );
}

#[test]
fn avf_null_camera_handle_calls_return_safe_error_codes() {
    // SAFETY: Every FFI entry point must tolerate a NULL camera handle safely.
    unsafe {
        sys::avf_camera_start(ptr::null_mut());
        sys::avf_camera_stop(ptr::null_mut());
        sys::avf_camera_cancel(ptr::null_mut());
        sys::avf_camera_reset_cancel(ptr::null_mut());
        sys::avf_camera_free(ptr::null_mut());

        let mut buf = [0u8; 16];
        let mut out_len: c_uint = 0;
        let mut out_w: c_uint = 0;
        let mut out_h: c_uint = 0;
        let mut out_seq: u64 = 0;
        let mut out_ts: u64 = 0;
        let mut out_exp: u64 = 0;
        let rc = sys::avf_camera_dequeue_timeout(
            ptr::null_mut(),
            0,
            buf.as_mut_ptr(),
            buf.len() as c_uint,
            &mut out_len,
            &mut out_w,
            &mut out_h,
            &mut out_seq,
            &mut out_ts,
            &mut out_exp,
        );
        assert_eq!(rc, AVF_ERR_STOPPED);

        let mut auto_exp: c_int = 0;
        let mut exp_us: u32 = 0;
        assert_eq!(
            sys::avf_set_auto_exposure(ptr::null_mut(), 1),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_get_auto_exposure(ptr::null_mut(), &mut auto_exp),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_get_auto_exposure(ptr::null_mut(), ptr::null_mut()),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_set_exposure_us(ptr::null_mut(), 1000),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_get_exposure_us(ptr::null_mut(), &mut exp_us),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_get_exposure_us(ptr::null_mut(), ptr::null_mut()),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_set_auto_focus(ptr::null_mut(), 1),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
        assert_eq!(
            sys::avf_set_auto_white_balance(ptr::null_mut(), 1),
            AVF_ERR_CONTROL_UNSUPPORTED
        );
    }
}

#[test]
fn avf_backend_lifecycle_before_open() {
    let mut backend = AvfBackend::default();

    assert!(matches!(
        backend.start(),
        Err(CameraError::StreamNotStarted)
    ));
    assert!(matches!(
        backend.dequeue(),
        Err(CameraError::StreamNotStarted)
    ));
    assert!(backend.stop().is_ok());
    assert!(backend.controls().is_none());

    let cancel = backend
        .cancel_handle()
        .expect("AvfBackend provides CancelHandle");
    assert!(!cancel.is_cancelled());
    cancel.cancel();
    assert!(cancel.is_cancelled());
    assert!(matches!(
        backend.dequeue(),
        Err(CameraError::StreamNotStarted)
    ));
}

// ─── Part 2: In-Process Objective-C Runtime Mocks (libobjc) ──────────────────

mod objc_mock {
    use super::*;

    pub type Id = *mut c_void;
    pub type Class = *mut c_void;
    pub type Sel = *mut c_void;
    pub type Ivar = *mut c_void;
    pub type Imp = *const c_void;

    #[repr(C, packed(4))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CMTime {
        pub value: i64,
        pub timescale: i32,
        pub flags: u32,
        pub epoch: i64,
    }

    pub const K_CMTIME_FLAGS_VALID: u32 = 1;
    pub const K_CMTIME_INVALID: CMTime = CMTime {
        value: 0,
        timescale: 0,
        flags: 0,
        epoch: 0,
    };

    impl CMTime {
        pub const fn make(value: i64, timescale: i32) -> Self {
            Self {
                value,
                timescale,
                flags: K_CMTIME_FLAGS_VALID,
                epoch: 0,
            }
        }

        pub const fn is_valid(self) -> bool {
            (self.flags & K_CMTIME_FLAGS_VALID) != 0
        }

        pub fn is_greater_than(self, other: Self) -> bool {
            if !self.is_valid() || !other.is_valid() {
                return false;
            }
            let lhs = (self.value as i128) * (other.timescale as i128);
            let rhs = (other.value as i128) * (self.timescale as i128);
            lhs > rhs
        }
    }

    #[link(name = "objc", kind = "dylib")]
    extern "C" {
        pub(super) fn objc_getClass(name: *const c_char) -> Class;
        fn objc_allocateClassPair(
            superclass: Class,
            name: *const c_char,
            extra_bytes: usize,
        ) -> Class;
        fn objc_registerClassPair(cls: Class);
        fn class_addIvar(
            cls: Class,
            name: *const c_char,
            size: usize,
            alignment: u8,
            types: *const c_char,
        ) -> i8;
        fn class_getInstanceVariable(cls: Class, name: *const c_char) -> Ivar;
        fn ivar_getOffset(ivar: Ivar) -> isize;
        fn class_addMethod(cls: Class, name: Sel, imp: Imp, types: *const c_char) -> i8;
        fn sel_registerName(name: *const c_char) -> Sel;
        pub(super) fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    extern "C" {
        static NSInvalidArgumentException: Id;
        fn CMVideoFormatDescriptionCreate(
            allocator: *const c_void,
            codec_type: u32,
            width: i32,
            height: i32,
            extensions: *const c_void,
            description_out: *mut *mut c_void,
        ) -> i32;
        fn CFRelease(value: *const c_void);
    }

    pub struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        pub fn new() -> Self {
            // SAFETY: `objc_autoreleasePoolPush` creates a thread-local pool token popped on drop.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `objc_autoreleasePoolPush` on the current thread.
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    #[derive(Clone, Copy)]
    pub struct MockClass {
        pub cls: Class,
        pub ivar_offset: isize,
    }

    // SAFETY: Registered Objective-C `Class` pointers and static ivar offsets are immutable and thread-safe.
    unsafe impl Send for MockClass {}
    // SAFETY: See above.
    unsafe impl Sync for MockClass {}

    pub(super) fn sel(name: &CStr) -> Sel {
        // SAFETY: `name` is a valid NUL-terminated C string.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    unsafe fn get_state_mut<'a, S>(this: Id, offset: isize) -> &'a mut S {
        let slot = (this as *mut u8).offset(offset) as *mut *mut S;
        let ptr = *slot;
        assert!(
            !ptr.is_null(),
            "mock ObjC instance accessed after Rust guard drop"
        );
        &mut *ptr
    }

    unsafe fn get_state_ref<'a, S>(this: Id, offset: isize) -> &'a S {
        let slot = (this as *mut u8).offset(offset) as *const *const S;
        let ptr = *slot;
        assert!(
            !ptr.is_null(),
            "mock ObjC instance accessed after Rust guard drop"
        );
        &*ptr
    }

    unsafe fn set_state_ptr<S>(this: Id, offset: isize, ptr: *mut S) {
        let slot = (this as *mut u8).offset(offset) as *mut *mut S;
        *slot = ptr;
    }

    unsafe fn nsstring_to_string(obj: Id) -> String {
        if obj.is_null() {
            return String::new();
        }
        let msg_cstr: unsafe extern "C" fn(Id, Sel) -> *const c_char =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let ptr = msg_cstr(obj, sel(c"UTF8String"));
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    unsafe fn raise_invalid_argument_exception(reason: &CStr) -> ! {
        let ns_string_cls = objc_getClass(c"NSString".as_ptr());
        assert!(!ns_string_cls.is_null());
        let str_with_utf8: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let ns_reason = str_with_utf8(
            ns_string_cls,
            sel(c"stringWithUTF8String:"),
            reason.as_ptr(),
        );

        let exc_cls = objc_getClass(c"NSException".as_ptr());
        assert!(!exc_cls.is_null());
        let exc_with_name: unsafe extern "C" fn(Id, Sel, Id, Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        let exc = exc_with_name(
            exc_cls,
            sel(c"exceptionWithName:reason:userInfo:"),
            NSInvalidArgumentException,
            ns_reason,
            ptr::null_mut(),
        );
        assert!(!exc.is_null());

        let raise_fn: unsafe extern "C-unwind" fn(Id, Sel) =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        raise_fn(exc, sel(c"raise"));
        unreachable!("NSException::raise must unwind");
    }

    pub struct MockObj<S> {
        obj: Id,
        ivar_offset: isize,
        state: Box<S>,
    }

    impl<S> MockObj<S> {
        pub fn new(class: MockClass, state: S) -> Self {
            let mut boxed = Box::new(state);
            // SAFETY: `class.cls` is a registered `NSObject` subclass; `alloc`/`init` returns a +1 retained instance.
            let obj = unsafe {
                let msg_id: unsafe extern "C" fn(Id, Sel) -> Id =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                let raw = msg_id(class.cls, sel(c"alloc"));
                assert!(!raw.is_null());
                let obj = msg_id(raw, sel(c"init"));
                assert!(!obj.is_null());
                set_state_ptr(obj, class.ivar_offset, (&mut *boxed) as *mut S);
                obj
            };
            Self {
                obj,
                ivar_offset: class.ivar_offset,
                state: boxed,
            }
        }

        pub fn ptr(&self) -> *mut c_void {
            self.obj
        }

        pub fn state(&self) -> &S {
            &self.state
        }

        pub fn state_mut(&mut self) -> &mut S {
            &mut self.state
        }
    }

    impl<S> Drop for MockObj<S> {
        fn drop(&mut self) {
            // SAFETY: Clear state pointer before releasing `obj` so any lingering ObjC reference cannot UAF `state`.
            unsafe {
                set_state_ptr::<S>(self.obj, self.ivar_offset, ptr::null_mut());
                let msg_void: unsafe extern "C" fn(Id, Sel) =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                msg_void(self.obj, sel(c"release"));
            }
        }
    }

    unsafe fn allocate_mock_class(name: &CStr) -> (Class, isize) {
        let super_cls = objc_getClass(c"NSObject".as_ptr());
        assert!(!super_cls.is_null());
        let cls = objc_allocateClassPair(super_cls, name.as_ptr(), 0);
        assert!(!cls.is_null(), "failed to allocate ObjC class {name:?}");

        let ptr_size = std::mem::size_of::<*mut c_void>();
        let ptr_align = std::mem::align_of::<*mut c_void>().trailing_zeros() as u8;
        let ok = class_addIvar(
            cls,
            c"_rust_state".as_ptr(),
            ptr_size,
            ptr_align,
            c"^v".as_ptr(),
        );
        assert_ne!(ok, 0);

        (cls, 0)
    }

    unsafe fn finish_mock_class(cls: Class) -> MockClass {
        objc_registerClassPair(cls);
        let ivar = class_getInstanceVariable(cls, c"_rust_state".as_ptr());
        assert!(!ivar.is_null());
        MockClass {
            cls,
            ivar_offset: ivar_getOffset(ivar),
        }
    }

    // ─── MockCaptureSession ──────────────────────────────────────────────────

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct StartRunningSnapshot {
        pub device_lock_held: bool,
        pub lock_count: usize,
        pub unlock_count: usize,
        pub active_format_ptr: *mut c_void,
        pub set_active_format_count: usize,
    }

    pub struct MockSessionState {
        pub supported_presets: Vec<String>,
        pub checked_presets: Vec<String>,
        pub chosen_preset: Option<String>,
        pub set_preset_calls: usize,
        pub throw_on_set: bool,
        pub is_running: bool,
        pub start_running_succeeds: bool,
        pub throw_on_start_running: bool,
        pub start_running_calls: usize,
        pub stop_running_calls: usize,
        pub linked_device_ptr: *mut c_void,
        pub start_running_snapshots: Vec<StartRunningSnapshot>,
    }

    impl Default for MockSessionState {
        fn default() -> Self {
            Self {
                supported_presets: Vec::new(),
                checked_presets: Vec::new(),
                chosen_preset: None,
                set_preset_calls: 0,
                throw_on_set: false,
                is_running: false,
                start_running_succeeds: true,
                throw_on_start_running: false,
                start_running_calls: 0,
                stop_running_calls: 0,
                linked_device_ptr: ptr::null_mut(),
                start_running_snapshots: Vec::new(),
            }
        }
    }

    static SESSION_CLASS: OnceLock<MockClass> = OnceLock::new();

    pub fn session_class() -> MockClass {
        *SESSION_CLASS.get_or_init(|| unsafe {
            let (cls, _) = allocate_mock_class(c"RustcvMockCaptureSession");
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"canSetSessionPreset:"),
                    mock_can_set_session_preset as Imp,
                    c"B@:@".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"setSessionPreset:"),
                    mock_set_session_preset as Imp,
                    c"v@:@".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"startRunning"),
                    mock_start_running as Imp,
                    c"v@:".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"stopRunning"),
                    mock_stop_running as Imp,
                    c"v@:".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"isRunning"),
                    mock_is_running as Imp,
                    c"B@:".as_ptr(),
                ),
                0
            );
            finish_mock_class(cls)
        })
    }

    unsafe extern "C" fn mock_can_set_session_preset(this: Id, _cmd: Sel, preset: Id) -> bool {
        let offset = session_class().ivar_offset;
        let preset_str = nsstring_to_string(preset);
        let state = get_state_mut::<MockSessionState>(this, offset);
        state.checked_presets.push(preset_str.clone());
        state.supported_presets.iter().any(|p| p == &preset_str)
    }

    unsafe extern "C-unwind" fn mock_set_session_preset(this: Id, _cmd: Sel, preset: Id) {
        let offset = session_class().ivar_offset;
        let throw = {
            let state = get_state_mut::<MockSessionState>(this, offset);
            state.set_preset_calls += 1;
            state.throw_on_set
        };
        if throw {
            raise_invalid_argument_exception(
                c"mock setSessionPreset: threw NSInvalidArgumentException",
            );
        }
        let preset_str = nsstring_to_string(preset);
        let state = get_state_mut::<MockSessionState>(this, offset);
        state.chosen_preset = Some(preset_str);
    }

    unsafe extern "C-unwind" fn mock_start_running(this: Id, _cmd: Sel) {
        let offset = session_class().ivar_offset;
        let (throw, succeeds, device_ptr) = {
            let state = get_state_mut::<MockSessionState>(this, offset);
            state.start_running_calls += 1;
            (
                state.throw_on_start_running,
                state.start_running_succeeds,
                state.linked_device_ptr,
            )
        };
        let snapshot = if !device_ptr.is_null() {
            let dev_state = get_state_ref::<MockDeviceState>(device_ptr, device_ivar_offset());
            Some(StartRunningSnapshot {
                device_lock_held: dev_state.lock_count > dev_state.unlock_count,
                lock_count: dev_state.lock_count,
                unlock_count: dev_state.unlock_count,
                active_format_ptr: dev_state.active_format_ptr,
                set_active_format_count: dev_state.set_active_format_count,
            })
        } else {
            None
        };
        {
            let state = get_state_mut::<MockSessionState>(this, offset);
            if let Some(snap) = snapshot {
                state.start_running_snapshots.push(snap);
            }
            if !throw && succeeds {
                state.is_running = true;
            }
        }
        if throw {
            raise_invalid_argument_exception(c"mock startRunning threw NSInvalidArgumentException");
        }
    }

    unsafe extern "C" fn mock_stop_running(this: Id, _cmd: Sel) {
        let offset = session_class().ivar_offset;
        let state = get_state_mut::<MockSessionState>(this, offset);
        state.stop_running_calls += 1;
        state.is_running = false;
    }

    unsafe extern "C" fn mock_is_running(this: Id, _cmd: Sel) -> bool {
        let offset = session_class().ivar_offset;
        get_state_ref::<MockSessionState>(this, offset).is_running
    }

    // ─── MockCaptureFormat & MockCaptureDevice ───────────────────────────────

    #[derive(Default)]
    pub struct MockFormatState {
        pub auto_vfr_supported: bool,
        pub format_description: *mut c_void,
    }

    impl MockFormatState {
        pub fn with_dimensions(width: i32, height: i32) -> Self {
            let mut description = ptr::null_mut();
            // SAFETY: Dimensions are valid and `description` is a writable out-pointer.
            let rc = unsafe {
                CMVideoFormatDescriptionCreate(
                    ptr::null(),
                    0x4247_5241, // 'BGRA'
                    width,
                    height,
                    ptr::null(),
                    &mut description,
                )
            };
            assert_eq!(rc, 0);
            assert!(!description.is_null());
            Self {
                auto_vfr_supported: false,
                format_description: description,
            }
        }
    }

    impl Drop for MockFormatState {
        fn drop(&mut self) {
            if !self.format_description.is_null() {
                // SAFETY: `with_dimensions` owns the CoreMedia create reference.
                unsafe { CFRelease(self.format_description) };
            }
        }
    }

    static FORMAT_CLASS: OnceLock<MockClass> = OnceLock::new();
    static FORMAT_NO_VFR_CLASS: OnceLock<MockClass> = OnceLock::new();

    pub fn format_class() -> MockClass {
        *FORMAT_CLASS.get_or_init(|| unsafe {
            let (cls, _) = allocate_mock_class(c"RustcvMockCaptureFormat");
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"isAutoVideoFrameRateSupported"),
                    mock_is_auto_vfr_supported as Imp,
                    c"B@:".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"formatDescription"),
                    mock_format_description as Imp,
                    c"^v@:".as_ptr(),
                ),
                0
            );
            finish_mock_class(cls)
        })
    }

    pub fn format_no_vfr_class() -> MockClass {
        *FORMAT_NO_VFR_CLASS.get_or_init(|| unsafe {
            let (cls, _) = allocate_mock_class(c"RustcvMockCaptureFormatNoVfr");
            finish_mock_class(cls)
        })
    }

    unsafe extern "C" fn mock_is_auto_vfr_supported(this: Id, _cmd: Sel) -> bool {
        let offset = format_class().ivar_offset;
        get_state_mut::<MockFormatState>(this, offset).auto_vfr_supported
    }

    unsafe extern "C" fn mock_format_description(this: Id, _cmd: Sel) -> *mut c_void {
        get_state_ref::<MockFormatState>(this, format_class().ivar_offset).format_description
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DurationOp {
        ResetMinInvalid,
        ResetMaxInvalid,
        SetMin(i64, i32),
        SetMax(i64, i32),
    }

    pub struct MockDeviceState {
        pub is_connected: bool,
        pub lock_succeeds: bool,
        pub lock_count: usize,
        pub unlock_count: usize,
        pub lock_thread_ids: Vec<std::thread::ThreadId>,
        pub unlock_thread_ids: Vec<std::thread::ThreadId>,
        pub exposure_mode: isize,
        pub focus_mode: isize,
        pub white_balance_mode: isize,
        pub set_active_format_count: usize,
        pub active_format_ptr: *mut c_void,
        pub auto_vfr_enabled: bool,
        pub set_auto_vfr_calls: Vec<bool>,
        pub min_duration: CMTime,
        pub max_duration: CMTime,
        pub duration_ops: Vec<DurationOp>,
        pub min_gt_max_violated: bool,
        pub throw_on_set_active_format: bool,
        pub throw_on_set_min_duration: bool,
        pub throw_on_set_max_duration: bool,
    }

    impl Default for MockDeviceState {
        fn default() -> Self {
            Self {
                is_connected: true,
                lock_succeeds: true,
                lock_count: 0,
                unlock_count: 0,
                lock_thread_ids: Vec::new(),
                unlock_thread_ids: Vec::new(),
                exposure_mode: 2,
                focus_mode: 2,
                white_balance_mode: 2,
                set_active_format_count: 0,
                active_format_ptr: ptr::null_mut(),
                auto_vfr_enabled: false,
                set_auto_vfr_calls: Vec::new(),
                min_duration: K_CMTIME_INVALID,
                max_duration: K_CMTIME_INVALID,
                duration_ops: Vec::new(),
                min_gt_max_violated: false,
                throw_on_set_active_format: false,
                throw_on_set_min_duration: false,
                throw_on_set_max_duration: false,
            }
        }
    }

    static DEVICE_CLASS: OnceLock<MockClass> = OnceLock::new();
    static DEVICE_NO_VFR_CLASS: OnceLock<MockClass> = OnceLock::new();

    unsafe fn add_common_device_methods(cls: Class) {
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"isConnected"),
                mock_is_connected as Imp,
                c"B@:".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"lockForConfiguration:"),
                mock_lock_for_configuration as Imp,
                c"B@:^@".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"unlockForConfiguration"),
                mock_unlock_for_configuration as Imp,
                c"v@:".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"activeFormat"),
                mock_active_format as Imp,
                c"@@:".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setActiveFormat:"),
                mock_set_active_format as Imp,
                c"v@:@".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"activeVideoMinFrameDuration"),
                mock_get_min_duration as Imp,
                c"{?=qiIq}@:".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setActiveVideoMinFrameDuration:"),
                mock_set_min_duration as Imp,
                c"v@:{?=qiIq}".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"activeVideoMaxFrameDuration"),
                mock_get_max_duration as Imp,
                c"{?=qiIq}@:".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setActiveVideoMaxFrameDuration:"),
                mock_set_max_duration as Imp,
                c"v@:{?=qiIq}".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"isExposureModeSupported:"),
                mock_is_control_mode_supported as Imp,
                c"B@:q".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setExposureMode:"),
                mock_set_exposure_mode as Imp,
                c"v@:q".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"isFocusModeSupported:"),
                mock_is_control_mode_supported as Imp,
                c"B@:q".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setFocusMode:"),
                mock_set_focus_mode as Imp,
                c"v@:q".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"isWhiteBalanceModeSupported:"),
                mock_is_control_mode_supported as Imp,
                c"B@:q".as_ptr(),
            ),
            0
        );
        assert_ne!(
            class_addMethod(
                cls,
                sel(c"setWhiteBalanceMode:"),
                mock_set_white_balance_mode as Imp,
                c"v@:q".as_ptr(),
            ),
            0
        );
    }

    pub fn device_class() -> MockClass {
        *DEVICE_CLASS.get_or_init(|| unsafe {
            let (cls, _) = allocate_mock_class(c"RustcvMockCaptureDevice");
            add_common_device_methods(cls);
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"isAutoVideoFrameRateEnabled"),
                    mock_is_auto_vfr_enabled as Imp,
                    c"B@:".as_ptr(),
                ),
                0
            );
            assert_ne!(
                class_addMethod(
                    cls,
                    sel(c"setAutoVideoFrameRateEnabled:"),
                    mock_set_auto_vfr_enabled as Imp,
                    c"v@:B".as_ptr(),
                ),
                0
            );
            finish_mock_class(cls)
        })
    }

    pub fn device_no_vfr_class() -> MockClass {
        *DEVICE_NO_VFR_CLASS.get_or_init(|| unsafe {
            let (cls, _) = allocate_mock_class(c"RustcvMockCaptureDeviceNoVfr");
            add_common_device_methods(cls);
            finish_mock_class(cls)
        })
    }

    unsafe fn device_ivar_offset() -> isize {
        // Both `MockCaptureDevice` and `MockCaptureDeviceNoVfr` have identical superclass + `_rust_state` layout.
        device_class().ivar_offset
    }

    unsafe extern "C" fn mock_is_connected(this: Id, _cmd: Sel) -> bool {
        get_state_ref::<MockDeviceState>(this, device_ivar_offset()).is_connected
    }

    unsafe extern "C" fn mock_active_format(this: Id, _cmd: Sel) -> Id {
        get_state_ref::<MockDeviceState>(this, device_ivar_offset()).active_format_ptr
    }

    unsafe extern "C" fn mock_lock_for_configuration(
        this: Id,
        _cmd: Sel,
        out_err: *mut Id,
    ) -> bool {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.lock_count += 1;
        state.lock_thread_ids.push(std::thread::current().id());
        if !state.lock_succeeds {
            if !out_err.is_null() {
                *out_err = ptr::null_mut();
            }
            return false;
        }
        true
    }

    unsafe extern "C" fn mock_unlock_for_configuration(this: Id, _cmd: Sel) {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.unlock_count += 1;
        state.unlock_thread_ids.push(std::thread::current().id());
    }

    unsafe extern "C" fn mock_is_control_mode_supported(
        _this: Id,
        _cmd: Sel,
        _mode: isize,
    ) -> bool {
        true
    }

    unsafe extern "C" fn mock_set_exposure_mode(this: Id, _cmd: Sel, mode: isize) {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.exposure_mode = mode;
    }

    unsafe extern "C" fn mock_set_focus_mode(this: Id, _cmd: Sel, mode: isize) {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.focus_mode = mode;
    }

    unsafe extern "C" fn mock_set_white_balance_mode(this: Id, _cmd: Sel, mode: isize) {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.white_balance_mode = mode;
    }

    unsafe extern "C-unwind" fn mock_set_active_format(this: Id, _cmd: Sel, fmt: Id) {
        let throw = {
            let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
            state.set_active_format_count += 1;
            state.throw_on_set_active_format
        };
        if throw {
            raise_invalid_argument_exception(
                c"mock setActiveFormat: threw NSInvalidArgumentException",
            );
        }
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.active_format_ptr = fmt;
    }

    unsafe extern "C" fn mock_is_auto_vfr_enabled(this: Id, _cmd: Sel) -> bool {
        get_state_mut::<MockDeviceState>(this, device_ivar_offset()).auto_vfr_enabled
    }

    unsafe extern "C" fn mock_set_auto_vfr_enabled(this: Id, _cmd: Sel, enabled: bool) {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.set_auto_vfr_calls.push(enabled);
        state.auto_vfr_enabled = enabled;
    }

    unsafe extern "C" fn mock_get_min_duration(this: Id, _cmd: Sel) -> CMTime {
        get_state_mut::<MockDeviceState>(this, device_ivar_offset()).min_duration
    }

    unsafe extern "C" fn mock_get_max_duration(this: Id, _cmd: Sel) -> CMTime {
        get_state_mut::<MockDeviceState>(this, device_ivar_offset()).max_duration
    }

    unsafe extern "C-unwind" fn mock_set_min_duration(this: Id, _cmd: Sel, dur: CMTime) {
        let (throw_forced, throw_vfr, throw_range) = {
            let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
            if state.throw_on_set_min_duration {
                (true, false, false)
            } else if dur.is_valid() && state.auto_vfr_enabled {
                (false, true, false)
            } else if dur.is_valid()
                && state.max_duration.is_valid()
                && dur.is_greater_than(state.max_duration)
            {
                state.min_gt_max_violated = true;
                (false, false, true)
            } else {
                if dur.is_valid() {
                    state
                        .duration_ops
                        .push(DurationOp::SetMin(dur.value, dur.timescale));
                } else {
                    state.duration_ops.push(DurationOp::ResetMinInvalid);
                }
                state.min_duration = dur;
                (false, false, false)
            }
        };

        if throw_forced {
            raise_invalid_argument_exception(
                c"mock setActiveVideoMinFrameDuration: threw NSInvalidArgumentException",
            );
        }
        if throw_vfr {
            raise_invalid_argument_exception(
                c"activeVideoMinFrameDuration forbidden while autoVideoFrameRateEnabled == YES",
            );
        }
        if throw_range {
            raise_invalid_argument_exception(
                c"activeVideoMinFrameDuration > activeVideoMaxFrameDuration",
            );
        }
    }

    unsafe extern "C-unwind" fn mock_set_max_duration(this: Id, _cmd: Sel, dur: CMTime) {
        let (throw_forced, throw_vfr, throw_range) = {
            let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
            if state.throw_on_set_max_duration {
                (true, false, false)
            } else if dur.is_valid() && state.auto_vfr_enabled {
                (false, true, false)
            } else if dur.is_valid()
                && state.min_duration.is_valid()
                && state.min_duration.is_greater_than(dur)
            {
                state.min_gt_max_violated = true;
                (false, false, true)
            } else {
                if dur.is_valid() {
                    state
                        .duration_ops
                        .push(DurationOp::SetMax(dur.value, dur.timescale));
                } else {
                    state.duration_ops.push(DurationOp::ResetMaxInvalid);
                }
                state.max_duration = dur;
                (false, false, false)
            }
        };

        if throw_forced {
            raise_invalid_argument_exception(
                c"mock setActiveVideoMaxFrameDuration: threw NSInvalidArgumentException",
            );
        }
        if throw_vfr {
            raise_invalid_argument_exception(
                c"activeVideoMaxFrameDuration forbidden while autoVideoFrameRateEnabled == YES",
            );
        }
        if throw_range {
            raise_invalid_argument_exception(
                c"activeVideoMaxFrameDuration < activeVideoMinFrameDuration",
            );
        }
    }
}

use objc_mock::{
    device_class, device_no_vfr_class, format_class, format_no_vfr_class, session_class,
    AutoreleasePool, CMTime, DurationOp, MockDeviceState, MockFormatState, MockObj,
    MockSessionState,
};

#[test]
fn session_preset_fallback_selects_closest_supported_preset() {
    let _pool = AutoreleasePool::new();

    let cases: [(&[&str], u32, u32, &str); 3] = [
        (
            &[
                "AVCaptureSessionPreset352x288",
                "AVCaptureSessionPreset640x480",
                "AVCaptureSessionPreset1280x720",
                "AVCaptureSessionPreset1920x1080",
            ],
            1280,
            720,
            "AVCaptureSessionPreset1280x720",
        ),
        (
            &[
                "AVCaptureSessionPreset352x288",
                "AVCaptureSessionPreset1280x720",
            ],
            1024,
            768,
            "AVCaptureSessionPreset1280x720",
        ),
        (
            &["AVCaptureSessionPreset1920x1080"],
            640,
            480,
            "AVCaptureSessionPreset1920x1080",
        ),
    ];

    for (supported, req_w, req_h, expected) in cases {
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                supported_presets: supported.iter().map(|s| (*s).to_string()).collect(),
                ..Default::default()
            },
        );
        // SAFETY: `session.ptr()` is a valid mock `AVCaptureSession`-compatible ObjC object.
        let rc = unsafe { avf_apply_session_preset_fallback(session.ptr(), req_w, req_h) };
        assert_eq!(rc, AVF_OK);
        assert_eq!(session.state().set_preset_calls, 1);
        assert_eq!(session.state().chosen_preset.as_deref(), Some(expected));
    }
}

#[test]
fn session_preset_fallback_uses_preset_high_when_fixed_presets_unsupported() {
    let _pool = AutoreleasePool::new();
    let session = MockObj::new(
        session_class(),
        MockSessionState {
            supported_presets: vec!["AVCaptureSessionPresetHigh".to_string()],
            ..Default::default()
        },
    );

    // SAFETY: `session.ptr()` is a valid mock ObjC session object.
    let rc = unsafe { avf_apply_session_preset_fallback(session.ptr(), 640, 480) };
    assert_eq!(rc, AVF_OK);
    assert_eq!(session.state().set_preset_calls, 1);
    assert_eq!(
        session.state().chosen_preset.as_deref(),
        Some("AVCaptureSessionPresetHigh")
    );
}

#[test]
fn session_preset_fallback_returns_err_without_calling_setter_when_no_presets_supported() {
    let _pool = AutoreleasePool::new();
    let session = MockObj::new(session_class(), MockSessionState::default());

    // SAFETY: `session.ptr()` is a valid mock ObjC session object.
    let rc = unsafe { avf_apply_session_preset_fallback(session.ptr(), 640, 480) };
    assert_eq!(rc, AVF_ERR_SESSION);
    assert_eq!(
        session.state().set_preset_calls,
        0,
        "setSessionPreset: must NOT be invoked when no presets are supported"
    );
    assert!(session.state().chosen_preset.is_none());
    assert!(
        session
            .state()
            .checked_presets
            .iter()
            .any(|p| p == "AVCaptureSessionPresetHigh"),
        "expected fallback to probe AVCaptureSessionPresetHigh"
    );
}

#[test]
fn session_preset_fallback_catches_ns_invalid_argument_exception() {
    let _pool = AutoreleasePool::new();
    let session = MockObj::new(
        session_class(),
        MockSessionState {
            supported_presets: vec!["AVCaptureSessionPreset640x480".to_string()],
            throw_on_set: true,
            ..Default::default()
        },
    );

    // SAFETY: `session.ptr()` is a valid mock ObjC session object that throws on `setSessionPreset:`.
    let rc = unsafe { avf_apply_session_preset_fallback(session.ptr(), 640, 480) };
    assert_eq!(rc, AVF_ERR_SESSION);
    assert_eq!(session.state().set_preset_calls, 1);
    assert!(session.state().chosen_preset.is_none());
}

#[test]
fn session_preset_fallback_rejects_null_session() {
    let _pool = AutoreleasePool::new();
    // SAFETY: Null session pointer exercises defensive check.
    let rc = unsafe { avf_apply_session_preset_fallback(ptr::null_mut(), 640, 480) };
    assert_eq!(rc, AVF_ERR_SESSION);
}

#[test]
fn configure_device_format_disables_vfr_resets_durations_and_keeps_lock() {
    let _pool = AutoreleasePool::new();
    let fmt = MockObj::new(
        format_class(),
        MockFormatState {
            auto_vfr_supported: true,
            ..Default::default()
        },
    );
    // Start with higher-FPS (1/60s) active durations + autoVideoFrameRateEnabled = YES,
    // then configure lower FPS (1/15s) to exercise both macOS 15+ VFR disable and min <= max reset.
    let dev = MockObj::new(
        device_class(),
        MockDeviceState {
            auto_vfr_enabled: true,
            min_duration: CMTime::make(1, 60),
            max_duration: CMTime::make(1, 60),
            ..Default::default()
        },
    );

    let mut lock_held: c_int = 0;
    let mut negotiated_fps: u32 = 0;
    // SAFETY: `dev.ptr()` and `fmt.ptr()` are valid mock ObjC objects; out-pointers are valid stack locals.
    let rc = unsafe {
        avf_configure_device_format(
            dev.ptr(),
            fmt.ptr(),
            1,
            1,
            15,
            0,
            15,
            15.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };

    assert_eq!(rc, AVF_OK);
    assert_eq!(lock_held, 1);
    assert_eq!(negotiated_fps, 15);
    assert_eq!(dev.state().lock_count, 1);
    assert_eq!(dev.state().unlock_count, 0);
    assert_eq!(dev.state().set_active_format_count, 1);
    assert_eq!(dev.state().active_format_ptr, fmt.ptr());
    assert!(!dev.state().auto_vfr_enabled);
    assert_eq!(dev.state().set_auto_vfr_calls, vec![false]);
    assert!(!dev.state().min_gt_max_violated);

    let ops = &dev.state().duration_ops;
    let first_set_idx = ops
        .iter()
        .position(|op| matches!(op, DurationOp::SetMin(_, _) | DurationOp::SetMax(_, _)))
        .expect("expected SetMin/SetMax operations");
    let reset_min_idx = ops
        .iter()
        .position(|op| matches!(op, DurationOp::ResetMinInvalid))
        .expect("expected ResetMinInvalid before setting duration");
    let reset_max_idx = ops
        .iter()
        .position(|op| matches!(op, DurationOp::ResetMaxInvalid))
        .expect("expected ResetMaxInvalid before setting duration");
    assert!(reset_min_idx < first_set_idx);
    assert!(reset_max_idx < first_set_idx);

    assert_eq!(dev.state().min_duration, CMTime::make(1, 15));
    assert_eq!(dev.state().max_duration, CMTime::make(1, 15));
}

#[test]
fn configure_device_format_without_vfr_selectors_succeeds() {
    let _pool = AutoreleasePool::new();
    let fmt = MockObj::new(format_no_vfr_class(), MockFormatState::default());
    let dev = MockObj::new(
        device_no_vfr_class(),
        MockDeviceState {
            min_duration: CMTime::make(1, 60),
            max_duration: CMTime::make(1, 60),
            ..Default::default()
        },
    );

    let mut lock_held: c_int = 0;
    let mut negotiated_fps: u32 = 0;
    // SAFETY: Mock objects do not implement macOS 15+ VFR selectors, testing `respondsToSelector:` guards.
    let rc = unsafe {
        avf_configure_device_format(
            dev.ptr(),
            fmt.ptr(),
            1,
            1,
            30,
            0,
            30,
            30.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };

    assert_eq!(rc, AVF_OK);
    assert_eq!(lock_held, 1);
    assert_eq!(negotiated_fps, 30);
    assert_eq!(dev.state().lock_count, 1);
    assert_eq!(dev.state().unlock_count, 0);
    assert!(!dev.state().min_gt_max_violated);
}

#[test]
fn configure_device_format_without_duration_only_sets_active_format() {
    let _pool = AutoreleasePool::new();
    let fmt = MockObj::new(format_class(), MockFormatState::default());
    let dev = MockObj::new(
        device_class(),
        MockDeviceState {
            min_duration: CMTime::make(1, 30),
            max_duration: CMTime::make(1, 30),
            ..Default::default()
        },
    );

    let mut lock_held: c_int = 0;
    let mut negotiated_fps: u32 = 0;
    // SAFETY: `has_duration = 0` skips frame-duration writes while still configuring `activeFormat`.
    let rc = unsafe {
        avf_configure_device_format(
            dev.ptr(),
            fmt.ptr(),
            0,
            0,
            0,
            1,
            0,
            30.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };

    assert_eq!(rc, AVF_OK);
    assert_eq!(lock_held, 1);
    assert_eq!(negotiated_fps, 30);
    assert_eq!(dev.state().set_active_format_count, 1);
    assert!(dev.state().duration_ops.is_empty());
}

#[test]
fn configure_device_format_unlocks_device_on_objc_exceptions() {
    let _pool = AutoreleasePool::new();

    for (throw_fmt, throw_min, throw_max, label) in [
        (true, false, false, "setActiveFormat:"),
        (false, true, false, "setActiveVideoMinFrameDuration:"),
        (false, false, true, "setActiveVideoMaxFrameDuration:"),
    ] {
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(
            device_class(),
            MockDeviceState {
                throw_on_set_active_format: throw_fmt,
                throw_on_set_min_duration: throw_min,
                throw_on_set_max_duration: throw_max,
                ..Default::default()
            },
        );

        let mut lock_held: c_int = 1;
        let mut negotiated_fps: u32 = 0;
        // SAFETY: Mock device throws `NSInvalidArgumentException` in the selected setter.
        let rc = unsafe {
            avf_configure_device_format(
                dev.ptr(),
                fmt.ptr(),
                1,
                1,
                30,
                0,
                30,
                30.0,
                &mut lock_held,
                &mut negotiated_fps,
            )
        };

        assert_eq!(rc, AVF_ERR_SESSION, "expected AVF_ERR_SESSION for {label}");
        assert_eq!(
            lock_held, 0,
            "out_config_lock_held must be 0 after exception in {label}"
        );
        assert_eq!(dev.state().lock_count, 1, "lock_count for {label}");
        assert_eq!(
            dev.state().unlock_count,
            dev.state().lock_count,
            "unlock_count must equal lock_count after exception in {label}"
        );
    }
}

#[test]
fn configure_device_format_returns_err_when_lock_denied() {
    let _pool = AutoreleasePool::new();
    let fmt = MockObj::new(format_class(), MockFormatState::default());
    let dev = MockObj::new(
        device_class(),
        MockDeviceState {
            lock_succeeds: false,
            ..Default::default()
        },
    );

    let mut lock_held: c_int = 1;
    let mut negotiated_fps: u32 = 0;
    // SAFETY: Mock device denies `lockForConfiguration:`.
    let rc = unsafe {
        avf_configure_device_format(
            dev.ptr(),
            fmt.ptr(),
            1,
            1,
            30,
            0,
            30,
            30.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };

    assert_eq!(rc, AVF_ERR_SESSION);
    assert_eq!(lock_held, 0);
    assert_eq!(dev.state().lock_count, 1);
    assert_eq!(dev.state().unlock_count, 0);
    assert_eq!(dev.state().set_active_format_count, 0);
}

#[test]
fn configure_device_format_rejects_null_device_or_format() {
    let _pool = AutoreleasePool::new();
    let fmt = MockObj::new(format_class(), MockFormatState::default());
    let dev = MockObj::new(device_class(), MockDeviceState::default());

    let mut lock_held: c_int = 1;
    let mut negotiated_fps: u32 = 0;
    // SAFETY: Null device pointer must return AVF_ERR_SESSION cleanly.
    let rc1 = unsafe {
        avf_configure_device_format(
            ptr::null_mut(),
            fmt.ptr(),
            1,
            1,
            30,
            0,
            30,
            30.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };
    assert_eq!(rc1, AVF_ERR_SESSION);
    assert_eq!(lock_held, 0);

    lock_held = 1;
    // SAFETY: Null format pointer must return AVF_ERR_SESSION cleanly without locking.
    let rc2 = unsafe {
        avf_configure_device_format(
            dev.ptr(),
            ptr::null_mut(),
            1,
            1,
            30,
            0,
            30,
            30.0,
            &mut lock_held,
            &mut negotiated_fps,
        )
    };
    assert_eq!(rc2, AVF_ERR_SESSION);
    assert_eq!(lock_held, 0);
    assert_eq!(dev.state().lock_count, 0);
    assert_eq!(dev.state().unlock_count, 0);
}

// ─── Part 3: CoreVideo Pixel Buffer Lock/Unlock & Copy Tests (Issue #28) ─────

mod corevideo_tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
    use std::sync::Mutex;

    pub(super) const K_CV_PIXEL_FORMAT_TYPE_32_BGRA: u32 = 0x4247_5241; // 'BGRA'
    const K_CV_PIXEL_FORMAT_TYPE_420_VIDEO: u32 = 0x3432_3076; // '420v'
    const K_CV_RETURN_SUCCESS: i32 = 0;
    const K_CV_RETURN_ERROR: i32 = -6660;
    const K_CV_RETURN_INVALID_ARGUMENT: i32 = -6661;

    pub(super) type AvfPixelBufferLockFn =
        unsafe extern "C" fn(pixel_buffer: *mut c_void, flags: u64) -> i32;

    #[link(name = "CoreVideo", kind = "framework")]
    extern "C" {
        fn CVPixelBufferCreate(
            allocator: *const c_void,
            width: usize,
            height: usize,
            pixel_format_type: u32,
            pixel_buffer_attributes: *const c_void,
            pixel_buffer_out: *mut *mut c_void,
        ) -> i32;
        fn CVPixelBufferCreateWithBytes(
            allocator: *const c_void,
            width: usize,
            height: usize,
            pixel_format_type: u32,
            base_address: *mut c_void,
            bytes_per_row: usize,
            release_callback: unsafe extern "C" fn(*mut c_void, *const c_void),
            release_refcon: *mut c_void,
            pixel_buffer_attributes: *const c_void,
            pixel_buffer_out: *mut *mut c_void,
        ) -> i32;
        fn CVPixelBufferRelease(pixel_buffer: *mut c_void);
        pub(super) fn CVPixelBufferLockBaseAddress(
            pixel_buffer: *mut c_void,
            lock_flags: u64,
        ) -> i32;
        pub(super) fn CVPixelBufferUnlockBaseAddress(
            pixel_buffer: *mut c_void,
            unlock_flags: u64,
        ) -> i32;
        fn CVPixelBufferGetBaseAddress(pixel_buffer: *mut c_void) -> *mut u8;
        fn CVPixelBufferGetBytesPerRow(pixel_buffer: *mut c_void) -> usize;
    }

    extern "C" {
        fn malloc(size: usize) -> *mut c_void;
        pub(super) fn free(ptr: *mut c_void);

        fn avf_copy_cv_pixel_buffer_bgra(
            img_buf_ptr: *mut c_void,
            target_w: u32,
            target_h: u32,
            io_buf: *mut *mut u8,
            io_cap: *mut u32,
            out_len: *mut u32,
            lock_fn: AvfPixelBufferLockFn,
            unlock_fn: AvfPixelBufferLockFn,
        ) -> c_int;
    }

    static COUNTER_TEST_MUTEX: Mutex<()> = Mutex::new(());
    static LOCK_CALLS: AtomicUsize = AtomicUsize::new(0);
    static UNLOCK_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_LOCK_RETURN: AtomicI32 = AtomicI32::new(K_CV_RETURN_ERROR);

    struct CounterGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl CounterGuard {
        fn acquire() -> Self {
            let guard = COUNTER_TEST_MUTEX
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            LOCK_CALLS.store(0, Ordering::SeqCst);
            UNLOCK_CALLS.store(0, Ordering::SeqCst);
            Self(guard)
        }
    }

    unsafe extern "C" fn failing_lock_fn(_pixel_buffer: *mut c_void, _flags: u64) -> i32 {
        LOCK_CALLS.fetch_add(1, Ordering::SeqCst);
        MOCK_LOCK_RETURN.load(Ordering::SeqCst)
    }

    unsafe extern "C" fn recording_noop_unlock_fn(_pixel_buffer: *mut c_void, _flags: u64) -> i32 {
        UNLOCK_CALLS.fetch_add(1, Ordering::SeqCst);
        K_CV_RETURN_SUCCESS
    }

    unsafe extern "C" fn counting_real_lock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        LOCK_CALLS.fetch_add(1, Ordering::SeqCst);
        CVPixelBufferLockBaseAddress(pixel_buffer, flags)
    }

    unsafe extern "C" fn counting_real_unlock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        UNLOCK_CALLS.fetch_add(1, Ordering::SeqCst);
        CVPixelBufferUnlockBaseAddress(pixel_buffer, flags)
    }

    pub(super) struct CvPixelBufferGuard(*mut c_void);

    unsafe extern "C" fn release_pixel_buffer_bytes(
        _refcon: *mut c_void,
        base_address: *const c_void,
    ) {
        // SAFETY: `create_with_stride` transfers a malloc allocation to CoreVideo.
        unsafe { free(base_address.cast_mut()) };
    }

    impl CvPixelBufferGuard {
        pub(super) fn create(width: usize, height: usize, pixel_format: u32) -> Self {
            let mut buf: *mut c_void = ptr::null_mut();
            // SAFETY: Passing null allocator/attributes and a valid stack out-pointer to CoreVideo.
            let rc = unsafe {
                CVPixelBufferCreate(
                    ptr::null(),
                    width,
                    height,
                    pixel_format,
                    ptr::null(),
                    &mut buf,
                )
            };
            assert_eq!(
                rc, K_CV_RETURN_SUCCESS,
                "CVPixelBufferCreate({width}x{height}, 0x{pixel_format:08x}) failed: {rc}"
            );
            assert!(!buf.is_null());
            Self(buf)
        }

        pub(super) fn create_with_stride(width: usize, height: usize, stride: usize) -> Self {
            assert!(stride >= width * 4);
            // SAFETY: The allocation covers every row and is released by CoreVideo's callback.
            let bytes = unsafe { malloc(stride.checked_mul(height).unwrap()) };
            assert!(!bytes.is_null());
            let mut buf = ptr::null_mut();
            // SAFETY: The backing allocation remains valid until `CVPixelBufferRelease`.
            let rc = unsafe {
                CVPixelBufferCreateWithBytes(
                    ptr::null(),
                    width,
                    height,
                    K_CV_PIXEL_FORMAT_TYPE_32_BGRA,
                    bytes,
                    stride,
                    release_pixel_buffer_bytes,
                    ptr::null_mut(),
                    ptr::null(),
                    &mut buf,
                )
            };
            if rc != K_CV_RETURN_SUCCESS {
                // SAFETY: CoreVideo did not take ownership on failure.
                unsafe { free(bytes) };
            }
            assert_eq!(rc, K_CV_RETURN_SUCCESS);
            assert!(!buf.is_null());
            Self(buf)
        }

        pub(super) fn as_ptr(&self) -> *mut c_void {
            self.0
        }

        pub(super) fn populate_bgra_rows(
            &self,
            width: usize,
            height: usize,
            mut pixel_at: impl FnMut(usize, usize) -> [u8; 4],
        ) -> usize {
            // SAFETY: `self.0` is a valid BGRA32 `CVPixelBufferRef`; balanced unlock follows below.
            let lock_rc = unsafe { CVPixelBufferLockBaseAddress(self.0, 0) };
            assert_eq!(lock_rc, K_CV_RETURN_SUCCESS);

            // SAFETY: Buffer is locked for CPU access above.
            let base = unsafe { CVPixelBufferGetBaseAddress(self.0) };
            assert!(!base.is_null());
            // SAFETY: Buffer is locked and non-planar BGRA32.
            let bytes_per_row = unsafe { CVPixelBufferGetBytesPerRow(self.0) };
            assert!(bytes_per_row >= width * 4);

            for y in 0..height {
                // SAFETY: Row `y < height` lies within `height * bytes_per_row` allocated bytes.
                let row = unsafe {
                    std::slice::from_raw_parts_mut(base.add(y * bytes_per_row), bytes_per_row)
                };
                // Fill stride padding bytes with a sentinel to catch any stride leakage.
                row.fill(0xEE);
                for x in 0..width {
                    let px = pixel_at(x, y);
                    row[x * 4..x * 4 + 4].copy_from_slice(&px);
                }
            }

            // SAFETY: Matches the successful `CVPixelBufferLockBaseAddress(..., 0)` above.
            let unlock_rc = unsafe { CVPixelBufferUnlockBaseAddress(self.0, 0) };
            assert_eq!(unlock_rc, K_CV_RETURN_SUCCESS);
            bytes_per_row
        }
    }

    impl Drop for CvPixelBufferGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `CVPixelBufferCreate` with +1 retain count.
                unsafe { CVPixelBufferRelease(self.0) };
            }
        }
    }

    pub(super) struct CBufferGuard {
        pub(super) ptr: *mut u8,
        pub(super) cap: u32,
    }

    impl CBufferGuard {
        pub(super) fn empty() -> Self {
            Self {
                ptr: ptr::null_mut(),
                cap: 0,
            }
        }

        fn filled(len: usize, fill: u8) -> Self {
            // SAFETY: `malloc` allocates `len` bytes that can be reallocated/freed by C `realloc`/`free`.
            let p = unsafe { malloc(len) as *mut u8 };
            assert!(!p.is_null(), "malloc({len}) failed");
            // SAFETY: `p` is valid for `len` writable bytes.
            unsafe { ptr::write_bytes(p, fill, len) };
            Self {
                ptr: p,
                cap: u32::try_from(len).expect("len fits in u32"),
            }
        }

        pub(super) fn as_slice(&self, len: usize) -> &[u8] {
            assert!(len <= self.cap as usize);
            if len == 0 {
                &[]
            } else {
                // SAFETY: `self.ptr` points to `self.cap` valid bytes.
                unsafe { std::slice::from_raw_parts(self.ptr, len) }
            }
        }
    }

    impl Drop for CBufferGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` came from C `malloc` or `realloc` in `bridge.m`.
                unsafe { free(self.ptr as *mut c_void) };
                self.ptr = ptr::null_mut();
                self.cap = 0;
            }
        }
    }

    #[test]
    fn copy_cv_pixel_buffer_returns_err_without_unlock_when_lock_fails() {
        let _guard = CounterGuard::acquire();
        let cv_buf = CvPixelBufferGuard::create(4, 4, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);

        for lock_err in [K_CV_RETURN_ERROR, K_CV_RETURN_INVALID_ARGUMENT] {
            LOCK_CALLS.store(0, Ordering::SeqCst);
            UNLOCK_CALLS.store(0, Ordering::SeqCst);
            MOCK_LOCK_RETURN.store(lock_err, Ordering::SeqCst);

            let mut io = CBufferGuard::filled(4 * 4 * 4, 0x5A);
            let mut out_len: u32 = 0xDEAD;

            // SAFETY: `cv_buf` is a live BGRA32 `CVPixelBufferRef`; `io` and `out_len` are valid.
            let rc = unsafe {
                avf_copy_cv_pixel_buffer_bgra(
                    cv_buf.as_ptr(),
                    4,
                    4,
                    &mut io.ptr,
                    &mut io.cap,
                    &mut out_len,
                    failing_lock_fn,
                    recording_noop_unlock_fn,
                )
            };

            assert_eq!(
                rc, AVF_ERR_SESSION,
                "expected AVF_ERR_SESSION for lock_err={lock_err}"
            );
            assert_eq!(LOCK_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(
                UNLOCK_CALLS.load(Ordering::SeqCst),
                0,
                "must NOT perform unbalanced unlock when lock returns {lock_err}"
            );
            assert_eq!(
                out_len, 0xDEAD,
                "out_len must remain untouched on lock failure"
            );
            assert!(
                io.as_slice(4 * 4 * 4).iter().all(|&b| b == 0x5A),
                "io_buf sentinel bytes must remain untouched on lock failure"
            );
        }
    }

    #[test]
    fn copy_cv_pixel_buffer_copies_padded_rows_with_balanced_lock_unlock() {
        let _guard = CounterGuard::acquire();
        const WIDTH: usize = 5;
        const HEIGHT: usize = 4;
        let cv_buf = CvPixelBufferGuard::create(WIDTH, HEIGHT, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);

        let mut expected = Vec::with_capacity(WIDTH * HEIGHT * 4);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                expected.extend_from_slice(&[
                    (y as u8).wrapping_mul(32).wrapping_add(x as u8),
                    0x40 + (y as u8),
                    0x80 + (x as u8),
                    0xFF,
                ]);
            }
        }

        let bytes_per_row = cv_buf.populate_bgra_rows(WIDTH, HEIGHT, |x, y| {
            [
                (y as u8).wrapping_mul(32).wrapping_add(x as u8),
                0x40 + (y as u8),
                0x80 + (x as u8),
                0xFF,
            ]
        });
        assert!(
            bytes_per_row > WIDTH * 4,
            "expected CoreVideo stride padding (bytes_per_row={bytes_per_row}, dst_row_bytes={})",
            WIDTH * 4
        );

        let mut io = CBufferGuard::empty();
        let mut out_len: u32 = 0;

        // SAFETY: `cv_buf` is a valid 5x4 BGRA32 buffer; `io` is initialized empty for `realloc`.
        let rc = unsafe {
            avf_copy_cv_pixel_buffer_bgra(
                cv_buf.as_ptr(),
                WIDTH as u32,
                HEIGHT as u32,
                &mut io.ptr,
                &mut io.cap,
                &mut out_len,
                counting_real_lock_fn,
                counting_real_unlock_fn,
            )
        };

        assert_eq!(rc, AVF_OK);
        assert_eq!(LOCK_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(UNLOCK_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(out_len, (WIDTH * HEIGHT * 4) as u32);
        assert!(io.cap >= out_len);
        assert_eq!(io.as_slice(out_len as usize), expected.as_slice());
    }

    #[test]
    fn copy_cv_pixel_buffer_scales_solid_color_with_balanced_lock_unlock() {
        let _guard = CounterGuard::acquire();
        let cv_buf = CvPixelBufferGuard::create(8, 4, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
        let solid = [0x11u8, 0x22, 0x33, 0xFF];
        cv_buf.populate_bgra_rows(8, 4, |_, _| solid);

        let mut io = CBufferGuard::empty();
        let mut out_len: u32 = 0;

        // SAFETY: `cv_buf` is a valid 8x4 BGRA32 buffer scaled down to 4x2 via `vImageScale_ARGB8888`.
        let rc = unsafe {
            avf_copy_cv_pixel_buffer_bgra(
                cv_buf.as_ptr(),
                4,
                2,
                &mut io.ptr,
                &mut io.cap,
                &mut out_len,
                counting_real_lock_fn,
                counting_real_unlock_fn,
            )
        };

        assert_eq!(rc, AVF_OK);
        assert_eq!(LOCK_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(UNLOCK_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(out_len, 4 * 2 * 4);

        let expected: Vec<u8> = solid.repeat(4 * 2);
        assert_eq!(io.as_slice(out_len as usize), expected.as_slice());
    }

    #[test]
    fn copy_cv_pixel_buffer_rejects_non_bgra32_and_invalid_inputs_without_locking() {
        let _guard = CounterGuard::acquire();
        let bgra_buf = CvPixelBufferGuard::create(4, 4, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
        let yuv_buf = CvPixelBufferGuard::create(8, 4, K_CV_PIXEL_FORMAT_TYPE_420_VIDEO);

        let cases: [(*mut c_void, u32, u32, &str); 8] = [
            (yuv_buf.as_ptr(), 8, 4, "non-BGRA32 420v format"),
            (ptr::null_mut(), 4, 4, "null img_buf_ptr"),
            (bgra_buf.as_ptr(), 0, 4, "zero target_w"),
            (bgra_buf.as_ptr(), 4, 0, "zero target_h"),
            (bgra_buf.as_ptr(), 0, 0, "zero target_w and target_h"),
            (
                bgra_buf.as_ptr(),
                65_536,
                65_536,
                "overflow 65536x65536x4 > u32::MAX",
            ),
            (
                bgra_buf.as_ptr(),
                u32::MAX,
                2,
                "overflow u32::MAX x 2 x 4 > u32::MAX",
            ),
            (
                bgra_buf.as_ptr(),
                2_147_529_989,
                2_147_437_308,
                "u64 wraparound 2147529989 x 2147437308 x 4",
            ),
        ];

        for (img_ptr, w, h, label) in cases {
            LOCK_CALLS.store(0, Ordering::SeqCst);
            UNLOCK_CALLS.store(0, Ordering::SeqCst);

            let mut io = CBufferGuard::empty();
            let mut out_len: u32 = 0xDEAD;

            // SAFETY: Tests invalid dimensions, null buffer, and non-BGRA32 format pre-lock guards.
            let rc = unsafe {
                avf_copy_cv_pixel_buffer_bgra(
                    img_ptr,
                    w,
                    h,
                    &mut io.ptr,
                    &mut io.cap,
                    &mut out_len,
                    counting_real_lock_fn,
                    counting_real_unlock_fn,
                )
            };

            assert_eq!(rc, AVF_ERR_SESSION, "expected AVF_ERR_SESSION for {label}");
            assert_eq!(
                LOCK_CALLS.load(Ordering::SeqCst),
                0,
                "must NOT lock for {label}"
            );
            assert_eq!(
                UNLOCK_CALLS.load(Ordering::SeqCst),
                0,
                "must NOT unlock for {label}"
            );
            assert_eq!(out_len, 0xDEAD, "out_len must remain untouched for {label}");
        }
    }

    #[test]
    fn validate_pixel_buffer_span_rejects_planar_overflow_and_truncated_backing_data() {
        extern "C" {
            fn avf_validate_pixel_buffer_span(
                hw_w: usize,
                hw_h: usize,
                row_bytes: usize,
                data_size: usize,
                is_planar: c_int,
            ) -> c_int;
        }

        // Exact fit for 4x3 BGRA with padded stride (32 B/row):
        // required = (3 - 1) * 32 + 4 * 4 = 80 bytes.
        // SAFETY: Pure arithmetic validation helper with no pointer dereferences.
        unsafe {
            assert_eq!(avf_validate_pixel_buffer_span(4, 3, 32, 80, 0), AVF_OK);
            assert_eq!(avf_validate_pixel_buffer_span(4, 3, 32, 96, 0), AVF_OK);
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 3, 32, 79, 0),
                AVF_ERR_SESSION,
                "truncated data_size by 1 byte must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 3, 32, 0, 0),
                AVF_ERR_SESSION,
                "zero data_size must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 3, 32, 96, 1),
                AVF_ERR_SESSION,
                "planar buffer must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 1, 16, 16, 0),
                AVF_OK,
                "single-row exact fit must succeed"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 1, 16, 15, 0),
                AVF_ERR_SESSION,
                "single-row truncated data_size must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 3, 15, 100, 0),
                AVF_ERR_SESSION,
                "row_bytes < hw_w * 4 must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(0, 3, 16, 100, 0),
                AVF_ERR_SESSION
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 0, 16, 100, 0),
                AVF_ERR_SESSION
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(usize::MAX / 4 + 1, 2, usize::MAX, usize::MAX, 0),
                AVF_ERR_SESSION,
                "hw_w * 4 overflow must be rejected"
            );
            assert_eq!(
                avf_validate_pixel_buffer_span(4, 3, usize::MAX / 2, usize::MAX, 0),
                AVF_ERR_SESSION,
                "(hw_h - 1) * row_bytes + row_min overflow must be rejected"
            );
        }
    }

    #[test]
    fn float_to_int_and_fps_range_helpers_handle_nan_inf_and_overflow_without_ub() {
        extern "C" {
            fn avf_pts_seconds_to_us(pts_sec: f64) -> u64;
            fn avf_is_valid_fps_range(min_fps: f64, max_fps: f64) -> c_int;
            fn avf_clamp_fps_u32(fps: f64) -> u32;
            fn avf_clamp_fps_i32(fps: f64) -> i32;
            fn avf_fps_to_milli(fps: f64) -> i64;
        }

        // SAFETY: Pure arithmetic helpers with no pointer dereferences.
        unsafe {
            // PTS seconds -> microseconds
            assert_eq!(avf_pts_seconds_to_us(0.0), 0);
            assert_eq!(avf_pts_seconds_to_us(-1.0), 0);
            assert_eq!(avf_pts_seconds_to_us(f64::NAN), 0);
            assert_eq!(avf_pts_seconds_to_us(f64::NEG_INFINITY), 0);
            assert_eq!(avf_pts_seconds_to_us(f64::INFINITY), 0);
            assert_eq!(avf_pts_seconds_to_us(1.5), 1_500_000);
            assert_eq!(avf_pts_seconds_to_us(1e20), u64::MAX);
            assert_eq!(avf_pts_seconds_to_us(18_446_744_073_709.6_f64), u64::MAX);

            // FPS range validation (rejects NaN, INFINITY, negative, zero max, inverted bounds)
            assert_eq!(avf_is_valid_fps_range(f64::NAN, 30.0), 0);
            assert_eq!(avf_is_valid_fps_range(30.0, f64::NAN), 0);
            assert_eq!(avf_is_valid_fps_range(1.0, f64::INFINITY), 0);
            assert_eq!(avf_is_valid_fps_range(-1.0, 30.0), 0);
            assert_eq!(avf_is_valid_fps_range(60.0, 30.0), 0);
            assert_eq!(avf_is_valid_fps_range(0.0, 0.0), 0);
            assert_ne!(avf_is_valid_fps_range(15.0, 60.0), 0);
            assert_ne!(avf_is_valid_fps_range(30.0, 30.0), 0);

            // Clamped u32 / i32 / milli-FPS conversions
            assert_eq!(avf_clamp_fps_u32(f64::NAN), 1);
            assert_eq!(avf_clamp_fps_u32(f64::NEG_INFINITY), 1);
            assert_eq!(avf_clamp_fps_u32(f64::INFINITY), 1);
            assert_eq!(avf_clamp_fps_u32(-5.0), 1);
            assert_eq!(avf_clamp_fps_u32(0.4), 1);
            assert_eq!(avf_clamp_fps_u32(29.97), 30);
            assert_eq!(avf_clamp_fps_u32(1e12), u32::MAX);

            assert_eq!(avf_clamp_fps_i32(f64::NAN), 1);
            assert_eq!(avf_clamp_fps_i32(f64::INFINITY), 1);
            assert_eq!(avf_clamp_fps_i32(-5.0), 1);
            assert_eq!(avf_clamp_fps_i32(59.94), 60);
            assert_eq!(avf_clamp_fps_i32(1e12), i32::MAX);

            assert_eq!(avf_fps_to_milli(f64::NAN), 0);
            assert_eq!(avf_fps_to_milli(f64::INFINITY), 0);
            assert_eq!(avf_fps_to_milli(-10.0), 0);
            assert_eq!(avf_fps_to_milli(29.97), 29_970);
            assert_eq!(avf_fps_to_milli(1e12), i64::from(u32::MAX) * 1000);
        }
    }
}

// ─── Part 4: Session Lifecycle State Machine Tests (Issue #29) ──────────────

mod lifecycle_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    extern "C" {
        fn avf_camera_start(cam: *mut sys::AvfCameraOpaque) -> c_int;

        pub(super) fn avf_camera_create_with_mocks(
            session_ptr: *mut c_void,
            device_ptr: *mut c_void,
            format_ptr: *mut c_void,
            has_duration: c_int,
            dur_val: i64,
            dur_ts: i32,
            max_fps_mode: c_int,
            fps: u32,
            clamped_fps: f64,
            width: u32,
            height: u32,
            config_lock_held: c_int,
        ) -> *mut sys::AvfCameraOpaque;

        fn avf_camera_mark_disconnected_for_test(cam: *mut sys::AvfCameraOpaque);

        fn avf_camera_set_source_limits_for_test(
            cam: *mut sys::AvfCameraOpaque,
            max_width: u32,
            max_height: u32,
            max_source_bytes: u64,
        );
    }

    pub(super) struct MockAvfCamGuard(*mut sys::AvfCameraOpaque);

    impl MockAvfCamGuard {
        pub(super) fn new(ptr: *mut sys::AvfCameraOpaque) -> Self {
            assert!(!ptr.is_null(), "avf_camera_create_with_mocks returned null");
            Self(ptr)
        }

        pub(super) fn as_ptr(&self) -> *mut sys::AvfCameraOpaque {
            self.0
        }

        pub(super) fn into_raw(mut self) -> *mut sys::AvfCameraOpaque {
            std::mem::replace(&mut self.0, ptr::null_mut())
        }

        pub(super) fn set_limits(&self, width: u32, height: u32, bytes: u64) {
            // SAFETY: The guard owns the handle; callers set limits outside capture callbacks.
            unsafe { avf_camera_set_source_limits_for_test(self.0, width, height, bytes) };
        }
    }

    impl Drop for MockAvfCamGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `avf_camera_create_with_mocks` and is freed once.
                unsafe { sys::avf_camera_free(self.0) };
                self.0 = ptr::null_mut();
            }
        }
    }

    fn create_mock_cam(
        session: &MockObj<MockSessionState>,
        device: &MockObj<MockDeviceState>,
        format: Option<&MockObj<MockFormatState>>,
        config_lock_held: c_int,
    ) -> MockAvfCamGuard {
        // SAFETY: `session`, `device`, and `format` are live mock ObjC objects whose Rust guards
        // outlive the returned `MockAvfCamGuard`.
        let cam = unsafe {
            avf_camera_create_with_mocks(
                session.ptr(),
                device.ptr(),
                format.map_or(ptr::null_mut(), MockObj::ptr),
                i32::from(format.is_some()),
                1,
                30,
                0,
                30,
                30.0,
                640,
                480,
                config_lock_held,
            )
        };
        MockAvfCamGuard::new(cam)
    }

    fn dequeue_with_watchdog(cam: *mut sys::AvfCameraOpaque) -> c_int {
        struct SendCam(*mut sys::AvfCameraOpaque);
        // SAFETY: Test-only wrapper; `cam` stays alive until `handle.join()` completes.
        unsafe impl Send for SendCam {}

        let send_cam = SendCam(cam);
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let send_cam = send_cam;
            let mut buf = [0u8; 64];
            let mut out_len: c_uint = 0;
            let mut out_w: c_uint = 0;
            let mut out_h: c_uint = 0;
            let mut out_seq: u64 = 0;
            let mut out_ts: u64 = 0;
            let mut out_exp: u64 = 0;
            // SAFETY: `send_cam.0` stays alive until after this thread is joined; out-pointers are valid.
            let rc = unsafe {
                sys::avf_camera_dequeue_timeout(
                    send_cam.0,
                    -1,
                    buf.as_mut_ptr(),
                    buf.len() as c_uint,
                    &mut out_len,
                    &mut out_w,
                    &mut out_h,
                    &mut out_seq,
                    &mut out_ts,
                    &mut out_exp,
                )
            };
            let _ = tx.send(rc);
        });

        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(rc) => {
                handle.join().expect("dequeue worker thread panicked");
                rc
            }
            Err(err) => {
                // Wake any blocked wait before joining so `cam` is never freed while in use.
                // SAFETY: `cam` is still alive under `MockAvfCamGuard` on the caller stack.
                unsafe { sys::avf_camera_cancel(cam) };
                let _ = handle.join();
                panic!("avf_camera_dequeue_timeout(cam, -1) hung past 2s watchdog: {err:?}");
            }
        }
    }

    #[test]
    fn preset_fallback_validates_native_format_before_start_running() {
        let _pool = AutoreleasePool::new();
        for (dimensions, expected_rc) in [
            (None, AVF_ERR_LIMIT),
            (Some((640, 480)), AVF_OK),
            (Some((1920, 1080)), AVF_ERR_LIMIT),
        ] {
            let fmt = MockObj::new(
                format_class(),
                dimensions
                    .map(|(w, h)| MockFormatState::with_dimensions(w, h))
                    .unwrap_or_default(),
            );
            let dev = MockObj::new(
                device_class(),
                MockDeviceState {
                    active_format_ptr: fmt.ptr(),
                    ..Default::default()
                },
            );
            let session = MockObj::new(
                session_class(),
                MockSessionState {
                    linked_device_ptr: dev.ptr(),
                    ..Default::default()
                },
            );
            let cam = create_mock_cam(&session, &dev, None, 0);
            cam.set_limits(640, 480, 640 * 480 * 4);

            // SAFETY: `cam` is a live mock camera handle.
            let rc = unsafe { avf_camera_start(cam.as_ptr()) };
            assert_eq!(rc, expected_rc, "unexpected result for {dimensions:?}");
            assert_eq!(
                session.state().start_running_calls,
                usize::from(expected_rc == AVF_OK),
                "out-of-limit or unknown native format must be rejected before startRunning"
            );
        }
    }

    #[test]
    fn failed_open_with_invalid_limits_releases_existing_camera() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(device_class(), MockDeviceState::default());
        let session = MockObj::new(session_class(), MockSessionState::default());
        let mut backend = AvfBackend::new();
        backend.cam = create_mock_cam(&session, &dev, Some(&fmt), 0).into_raw();
        let cfg = CameraConfig::new()
            .decode_limits(FrameDecodeLimits::default().with_max_dimensions(320, 240));

        assert!(matches!(
            backend.open("unused", &cfg),
            Err(CameraError::DecodeError(_))
        ));
        assert!(backend.cam.is_null());
        assert!(matches!(
            backend.dequeue(),
            Err(CameraError::StreamNotStarted)
        ));
    }

    #[test]
    fn dequeue_before_start_returns_stopped_immediately_without_hanging() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(device_class(), MockDeviceState::default());
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 0);

        let rc = dequeue_with_watchdog(cam.as_ptr());
        assert_eq!(rc, AVF_ERR_STOPPED);
        assert_eq!(session.state().start_running_calls, 0);
    }

    #[test]
    fn start_preserves_pre_start_disconnect_notification_without_starting_session() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(
            device_class(),
            MockDeviceState {
                lock_count: 1,
                active_format_ptr: fmt.ptr(),
                ..Default::default()
            },
        );
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 1);

        // SAFETY: `cam` is a live mock camera handle; simulates AVCaptureDeviceWasDisconnectedNotification.
        unsafe { avf_camera_mark_disconnected_for_test(cam.as_ptr()) };

        // SAFETY: `cam` is a live mock camera handle.
        let start_rc = unsafe { avf_camera_start(cam.as_ptr()) };
        assert_eq!(start_rc, AVF_ERR_DISCONNECTED);
        assert_eq!(
            session.state().start_running_calls,
            0,
            "must NOT invoke [session startRunning] after pre-start disconnect"
        );
        assert_eq!(dequeue_with_watchdog(cam.as_ptr()), AVF_ERR_DISCONNECTED);
    }

    #[test]
    fn start_returns_disconnected_when_device_is_not_connected() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(
            device_class(),
            MockDeviceState {
                is_connected: false,
                lock_count: 1,
                active_format_ptr: fmt.ptr(),
                ..Default::default()
            },
        );
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 1);

        // SAFETY: `cam` is a live mock camera handle whose device reports `isConnected = NO`.
        let start_rc = unsafe { avf_camera_start(cam.as_ptr()) };
        assert_eq!(start_rc, AVF_ERR_DISCONNECTED);
        assert_eq!(
            session.state().start_running_calls,
            0,
            "must NOT invoke [session startRunning] when device.isConnected == NO"
        );
        assert_eq!(dequeue_with_watchdog(cam.as_ptr()), AVF_ERR_DISCONNECTED);
    }

    #[test]
    fn start_returns_session_error_and_unlocks_when_session_fails_to_run_or_throws() {
        let _pool = AutoreleasePool::new();

        for (start_succeeds, throw_on_start, label) in [
            (false, false, "session.isRunning remains NO"),
            (true, true, "startRunning throws NSInvalidArgumentException"),
        ] {
            let fmt = MockObj::new(format_class(), MockFormatState::default());
            let dev = MockObj::new(
                device_class(),
                MockDeviceState {
                    lock_count: 1,
                    active_format_ptr: fmt.ptr(),
                    ..Default::default()
                },
            );
            let session = MockObj::new(
                session_class(),
                MockSessionState {
                    start_running_succeeds: start_succeeds,
                    throw_on_start_running: throw_on_start,
                    linked_device_ptr: dev.ptr(),
                    ..Default::default()
                },
            );
            let cam = create_mock_cam(&session, &dev, Some(&fmt), 1);

            // SAFETY: `cam` is a live mock camera handle.
            let start_rc = unsafe { avf_camera_start(cam.as_ptr()) };
            assert_eq!(
                start_rc, AVF_ERR_SESSION,
                "expected AVF_ERR_SESSION for {label}"
            );
            assert_eq!(
                session.state().start_running_calls,
                1,
                "expected 1 startRunning attempt for {label}"
            );
            assert_eq!(
                dev.state().unlock_count,
                1,
                "config_lock_held must be unlocked in @finally for {label}"
            );
            assert_eq!(
                dequeue_with_watchdog(cam.as_ptr()),
                AVF_ERR_STOPPED,
                "dequeue after failed start must return AVF_ERR_STOPPED for {label}"
            );
        }
    }

    #[test]
    fn stop_then_restart_reacquires_lock_and_restores_active_format_before_start_running() {
        let _pool = AutoreleasePool::new();
        let mock_fmt = MockObj::new(
            format_class(),
            MockFormatState {
                auto_vfr_supported: true,
                ..Default::default()
            },
        );
        let clobbered_fmt = MockObj::new(format_class(), MockFormatState::default());
        let mut dev = MockObj::new(
            device_class(),
            MockDeviceState {
                lock_count: 1,
                active_format_ptr: mock_fmt.ptr(),
                set_active_format_count: 1,
                min_duration: CMTime::make(1, 30),
                max_duration: CMTime::make(1, 30),
                ..Default::default()
            },
        );
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&mock_fmt), 1);

        // 1. First start: config lock from open() is held during startRunning, then unlocked.
        // SAFETY: `cam` is a live mock camera handle.
        let rc1 = unsafe { avf_camera_start(cam.as_ptr()) };
        assert_eq!(rc1, AVF_OK);
        assert_eq!(session.state().start_running_calls, 1);
        let snap1 = session.state().start_running_snapshots[0];
        assert!(
            snap1.device_lock_held && snap1.lock_count > snap1.unlock_count,
            "device lock must be held during 1st startRunning: {snap1:?}"
        );
        assert_eq!(dev.state().lock_count, 1);
        assert_eq!(dev.state().unlock_count, 1);

        // 2. Stop session and verify dequeue returns AVF_ERR_STOPPED.
        // SAFETY: `cam` is a live mock camera handle.
        unsafe { sys::avf_camera_stop(cam.as_ptr()) };
        assert_eq!(session.state().stop_running_calls, 1);
        assert_eq!(dequeue_with_watchdog(cam.as_ptr()), AVF_ERR_STOPPED);

        // 3. Simulate AVFoundation clobbering activeFormat/frame duration while unlocked.
        dev.state_mut().active_format_ptr = clobbered_fmt.ptr();
        dev.state_mut().min_duration = CMTime::make(1, 60);
        dev.state_mut().max_duration = CMTime::make(1, 60);
        let set_fmt_before_restart = dev.state().set_active_format_count;

        // 4. Second start: must re-lock device, re-apply mock_fmt BEFORE startRunning, and unlock after.
        // SAFETY: `cam` is a live mock camera handle.
        let rc2 = unsafe { avf_camera_start(cam.as_ptr()) };
        assert_eq!(rc2, AVF_OK);
        assert_eq!(dev.state().lock_count, 2);
        assert_eq!(dev.state().unlock_count, 2);
        assert_eq!(dev.state().active_format_ptr, mock_fmt.ptr());
        assert_eq!(dev.state().min_duration, CMTime::make(1, 30));
        assert_eq!(dev.state().max_duration, CMTime::make(1, 30));
        assert_eq!(session.state().start_running_calls, 2);

        let snap2 = session.state().start_running_snapshots[1];
        assert!(
            snap2.device_lock_held && snap2.lock_count > snap2.unlock_count,
            "device lock must be held during 2nd startRunning: {snap2:?}"
        );
        assert_eq!(
            snap2.active_format_ptr,
            mock_fmt.ptr(),
            "activeFormat must be restored to mock_fmt BEFORE 2nd startRunning"
        );
        assert!(
            snap2.set_active_format_count > set_fmt_before_restart,
            "setActiveFormat: must have been invoked before 2nd startRunning"
        );
    }

    #[test]
    fn controls_before_start_and_cross_thread_start_preserve_same_thread_lock_pairing() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(device_class(), MockDeviceState::default());
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        // Matches the post-`open_by_id` invariant: `config_lock_held == 0` when returned to Rust.
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 0);

        // Calling control setters before `start()` must cleanly lock/unlock on the caller thread.
        // SAFETY: `cam` is a live mock camera handle.
        unsafe {
            assert_eq!(sys::avf_set_auto_exposure(cam.as_ptr(), 0), AVF_OK);
            assert_eq!(sys::avf_set_auto_focus(cam.as_ptr(), 0), AVF_OK);
            assert_eq!(sys::avf_set_auto_white_balance(cam.as_ptr(), 0), AVF_OK);
        }
        assert_eq!(dev.state().lock_count, 3);
        assert_eq!(dev.state().unlock_count, 3);

        // Moving the handle to a different thread (mirroring `AvfBackend: Send`) and calling
        // `start()` + `stop()` must acquire and release the lock strictly on that worker thread.
        let cam_addr = cam.as_ptr() as usize;
        let worker_tid = std::thread::spawn(move || {
            let ptr = cam_addr as *mut sys::AvfCameraOpaque;
            // SAFETY: `cam` outlives this scoped join and no other thread touches `ptr`.
            let rc = unsafe { avf_camera_start(ptr) };
            assert_eq!(rc, AVF_OK);
            // SAFETY: `ptr` is still valid until `cam` drops after `join()`.
            unsafe { sys::avf_camera_stop(ptr) };
            std::thread::current().id()
        })
        .join()
        .expect("worker thread must not panic");

        assert_eq!(dev.state().lock_count, 4);
        assert_eq!(dev.state().unlock_count, 4);
        assert_eq!(
            dev.state().lock_thread_ids,
            dev.state().unlock_thread_ids,
            "every lockForConfiguration must be paired with unlockForConfiguration on the same thread"
        );
        assert_eq!(dev.state().lock_thread_ids[3], worker_tid);
        assert_eq!(dev.state().unlock_thread_ids[3], worker_tid);
        assert_eq!(dev.state().active_format_ptr, fmt.ptr());
    }

    #[test]
    fn controls_do_not_nested_lock_or_unlock_when_config_lock_held() {
        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(
            device_class(),
            MockDeviceState {
                lock_count: 1,
                ..Default::default()
            },
        );
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 1);

        // SAFETY: `cam` is a live mock camera handle with `config_lock_held == 1`.
        unsafe {
            assert_eq!(sys::avf_set_auto_exposure(cam.as_ptr(), 0), AVF_OK);
            assert_eq!(sys::avf_set_auto_focus(cam.as_ptr(), 0), AVF_OK);
            assert_eq!(sys::avf_set_auto_white_balance(cam.as_ptr(), 0), AVF_OK);
        }
        assert_eq!(
            dev.state().lock_count,
            1,
            "controls must not issue nested lockForConfiguration when config_lock_held == 1"
        );
        assert_eq!(
            dev.state().unlock_count,
            0,
            "controls must not prematurely unlock when config_lock_held == 1"
        );

        // Defense-in-depth: `avf_camera_stop` must release a retained config lock.
        // SAFETY: `cam` is a live mock camera handle.
        unsafe { sys::avf_camera_stop(cam.as_ptr()) };
        assert_eq!(dev.state().unlock_count, 1);
    }

    #[test]
    fn cond_wait_rc_classification_and_dequeue_timeouts_handle_zero_positive_and_cancel() {
        extern "C" {
            fn avf_classify_cond_wait_rc(rc: c_int) -> c_int;
        }

        // Darwin `<sys/errno.h>` constants.
        const DARWIN_EPERM: c_int = 1;
        const DARWIN_EINVAL: c_int = 22;
        const DARWIN_ETIMEDOUT: c_int = 60;

        // SAFETY: Pure integer classification helper.
        unsafe {
            assert_eq!(avf_classify_cond_wait_rc(0), 0);
            assert_eq!(avf_classify_cond_wait_rc(DARWIN_ETIMEDOUT), 1);
            assert_eq!(avf_classify_cond_wait_rc(DARWIN_EINVAL), -1);
            assert_eq!(avf_classify_cond_wait_rc(DARWIN_EPERM), -1);
        }

        let _pool = AutoreleasePool::new();
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(device_class(), MockDeviceState::default());
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        let cam = create_mock_cam(&session, &dev, Some(&fmt), 0);
        // SAFETY: `cam` is a live mock camera handle.
        assert_eq!(unsafe { avf_camera_start(cam.as_ptr()) }, AVF_OK);

        let mut buf = [0u8; 64];
        let mut out_len = 0u32;
        let mut out_w = 0u32;
        let mut out_h = 0u32;
        let mut out_seq = 0u64;
        let mut out_ts = 0u64;
        let mut out_exp = 0u64;

        // 0 ms timeout returns AVF_ERR_TIMEOUT immediately.
        // SAFETY: All pointers are valid stack locals and `cam` is live.
        let rc_zero = unsafe {
            sys::avf_camera_dequeue_timeout(
                cam.as_ptr(),
                0,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut out_len,
                &mut out_w,
                &mut out_h,
                &mut out_seq,
                &mut out_ts,
                &mut out_exp,
            )
        };
        assert_eq!(rc_zero, AVF_ERR_TIMEOUT);

        // Short positive timeout returns AVF_ERR_TIMEOUT promptly.
        let rc_pos = unsafe {
            sys::avf_camera_dequeue_timeout(
                cam.as_ptr(),
                15,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut out_len,
                &mut out_w,
                &mut out_h,
                &mut out_seq,
                &mut out_ts,
                &mut out_exp,
            )
        };
        assert_eq!(rc_pos, AVF_ERR_TIMEOUT);

        // Indefinite wait (`timeout_ms = -1`) wakes cleanly with AVF_ERR_CANCELLED on cancel.
        let cam_addr = cam.as_ptr() as usize;
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            // SAFETY: `avf_camera_cancel` is thread-safe and `cam` outlives this join.
            unsafe { sys::avf_camera_cancel(cam_addr as *mut sys::AvfCameraOpaque) };
        });
        let rc_cancel = unsafe {
            sys::avf_camera_dequeue_timeout(
                cam.as_ptr(),
                -1,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut out_len,
                &mut out_w,
                &mut out_h,
                &mut out_seq,
                &mut out_ts,
                &mut out_exp,
            )
        };
        canceller.join().expect("canceller thread must not panic");
        assert_eq!(rc_cancel, AVF_ERR_CANCELLED);
    }
}

// ─── Part 5: Runloop Re-Entrancy & Lock-Free vImage Staging Tests (Issue #40)

mod runloop_and_staging_tests {
    use super::*;
    use corevideo_tests::{
        free, AvfPixelBufferLockFn, CBufferGuard, CVPixelBufferLockBaseAddress,
        CVPixelBufferUnlockBaseAddress, CvPixelBufferGuard, K_CV_PIXEL_FORMAT_TYPE_32_BGRA,
    };
    use lifecycle_tests::{avf_camera_create_with_mocks, MockAvfCamGuard};
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::{mpsc, Mutex};
    use std::time::Duration;

    extern "C" {
        fn avf_should_pump_discovery_runloop(is_main_thread: c_int) -> c_int;

        fn avf_copy_cv_pixel_buffer_bgra_with_scratch(
            img_buf_ptr: *mut c_void,
            target_w: u32,
            target_h: u32,
            io_buf: *mut *mut u8,
            io_cap: *mut u32,
            out_len: *mut u32,
            io_vimage_buf: *mut *mut c_void,
            io_vimage_cap: *mut usize,
            lock_fn: AvfPixelBufferLockFn,
            unlock_fn: AvfPixelBufferLockFn,
        ) -> c_int;

        pub(super) fn avf_camera_ingest_pixel_buffer_for_test(
            cam: *mut sys::AvfCameraOpaque,
            img_buf_ptr: *mut c_void,
            ts_us: u64,
            exposure_us: u64,
            lock_fn: AvfPixelBufferLockFn,
            unlock_fn: AvfPixelBufferLockFn,
        ) -> c_int;

    }

    struct VimageScratchGuard {
        buf: *mut c_void,
        cap: usize,
    }

    impl VimageScratchGuard {
        fn empty() -> Self {
            Self {
                buf: ptr::null_mut(),
                cap: 0,
            }
        }
    }

    impl Drop for VimageScratchGuard {
        fn drop(&mut self) {
            if !self.buf.is_null() {
                // SAFETY: `self.buf` was allocated/reallocated by C `realloc` in `bridge.m`.
                unsafe { free(self.buf) };
                self.buf = ptr::null_mut();
                self.cap = 0;
            }
        }
    }

    static LOCK_HOOK_MUTEX: Mutex<()> = Mutex::new(());
    static HOOK_CAM_PTR: AtomicPtr<sys::AvfCameraOpaque> = AtomicPtr::new(ptr::null_mut());

    unsafe extern "C" fn cancel_during_lock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        let cam = HOOK_CAM_PTR.load(Ordering::SeqCst);
        assert!(!cam.is_null(), "HOOK_CAM_PTR must be set before lock_fn");
        // Invoking `avf_camera_cancel` on the SAME thread inside `lock_fn` deadlocks if
        // `sync->mutex` is held across pixel-buffer lock + `vImageScale_ARGB8888`.
        sys::avf_camera_cancel(cam);
        CVPixelBufferLockBaseAddress(pixel_buffer, flags)
    }

    unsafe extern "C" fn stop_during_lock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        let cam = HOOK_CAM_PTR.load(Ordering::SeqCst);
        assert!(!cam.is_null(), "HOOK_CAM_PTR must be set before lock_fn");
        // Invoking `avf_camera_stop` on the SAME thread inside `lock_fn` verifies both
        // lock-free staging and that a concurrent stop discards the in-flight frame.
        sys::avf_camera_stop(cam);
        CVPixelBufferLockBaseAddress(pixel_buffer, flags)
    }

    unsafe extern "C" fn real_lock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        CVPixelBufferLockBaseAddress(pixel_buffer, flags)
    }

    unsafe extern "C" fn real_unlock_fn(pixel_buffer: *mut c_void, flags: u64) -> i32 {
        CVPixelBufferUnlockBaseAddress(pixel_buffer, flags)
    }

    pub(super) fn create_started_mock_cam(
        target_w: u32,
        target_h: u32,
    ) -> (
        MockObj<MockFormatState>,
        MockObj<MockDeviceState>,
        MockObj<MockSessionState>,
        MockAvfCamGuard,
    ) {
        let fmt = MockObj::new(format_class(), MockFormatState::default());
        let dev = MockObj::new(
            device_class(),
            MockDeviceState {
                lock_count: 1,
                active_format_ptr: fmt.ptr(),
                ..Default::default()
            },
        );
        let session = MockObj::new(
            session_class(),
            MockSessionState {
                linked_device_ptr: dev.ptr(),
                ..Default::default()
            },
        );
        // SAFETY: `session`, `dev`, and `fmt` stay alive in the returned tuple.
        let cam_ptr = unsafe {
            avf_camera_create_with_mocks(
                session.ptr(),
                dev.ptr(),
                fmt.ptr(),
                1,
                1,
                30,
                0,
                30,
                30.0,
                target_w,
                target_h,
                1,
            )
        };
        let cam = MockAvfCamGuard::new(cam_ptr);
        // SAFETY: `cam` is a freshly created mock camera handle.
        let start_rc = unsafe { sys::avf_camera_start(cam.as_ptr()) };
        assert_eq!(start_rc, AVF_OK);
        (fmt, dev, session, cam)
    }

    fn run_ingest_with_watchdog(
        cam: *mut sys::AvfCameraOpaque,
        img_buf: *mut c_void,
        ts_us: u64,
        exposure_us: u64,
        lock_fn: AvfPixelBufferLockFn,
        unlock_fn: AvfPixelBufferLockFn,
    ) -> c_int {
        struct SendPtrs(*mut sys::AvfCameraOpaque, *mut c_void);
        // SAFETY: Test-only wrapper; `cam` and `img_buf` stay alive until `handle.join()`.
        unsafe impl Send for SendPtrs {}

        let send = SendPtrs(cam, img_buf);
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let send = send;
            // SAFETY: Pointers remain valid for the duration of the scoped worker.
            let rc = unsafe {
                avf_camera_ingest_pixel_buffer_for_test(
                    send.0,
                    send.1,
                    ts_us,
                    exposure_us,
                    lock_fn,
                    unlock_fn,
                )
            };
            let _ = tx.send(rc);
        });

        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(rc) => {
                handle.join().expect("ingest worker thread panicked");
                rc
            }
            Err(err) => {
                // Keep thread detached only after reporting deadlock clearly; process exits on panic.
                panic!(
                    "avf_camera_ingest_pixel_buffer_for_test deadlocked past 2s watchdog \
                     (sync->mutex likely held across lock_fn/vImageScale): {err:?}"
                );
            }
        }
    }

    #[test]
    fn discovery_runloop_pump_skips_main_thread_and_allows_background_threads() {
        // SAFETY: Pure predicate taking an `int` flag.
        unsafe {
            assert_eq!(
                avf_should_pump_discovery_runloop(1),
                0,
                "main thread must NEVER pump kCFRunLoopDefaultMode"
            );
            assert_eq!(
                avf_should_pump_discovery_runloop(-1),
                0,
                "non-zero is_main_thread must skip runloop pump"
            );
            assert_eq!(
                avf_should_pump_discovery_runloop(0),
                1,
                "background threads may pump kCFRunLoopDefaultMode"
            );
        }
    }

    #[test]
    fn ingest_pixel_buffer_runs_copy_and_vimage_scale_outside_sync_mutex() {
        let _pool = AutoreleasePool::new();
        let _hook_guard = LOCK_HOOK_MUTEX
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // 1. Cancel invoked on the SAME thread inside `lock_fn` while scaling 8x8 -> 4x4.
        {
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(4, 4);
            let cv_buf = CvPixelBufferGuard::create(8, 8, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
            cv_buf.populate_bgra_rows(8, 8, |_, _| [0x11, 0x22, 0x33, 0xFF]);

            HOOK_CAM_PTR.store(cam.as_ptr(), Ordering::SeqCst);
            let ingest_rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                cv_buf.as_ptr(),
                10_000,
                250,
                cancel_during_lock_fn,
                real_unlock_fn,
            );
            HOOK_CAM_PTR.store(ptr::null_mut(), Ordering::SeqCst);

            assert_eq!(ingest_rc, AVF_OK);

            let mut out_buf = [0u8; 64];
            let mut out_len: c_uint = 0;
            let mut out_w: c_uint = 0;
            let mut out_h: c_uint = 0;
            let mut out_seq: u64 = 0;
            let mut out_ts: u64 = 0;
            let mut out_exp: u64 = 0;
            // SAFETY: `cam` is live and all out-pointers are valid stack locals.
            let dq_rc = unsafe {
                sys::avf_camera_dequeue_timeout(
                    cam.as_ptr(),
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len() as c_uint,
                    &mut out_len,
                    &mut out_w,
                    &mut out_h,
                    &mut out_seq,
                    &mut out_ts,
                    &mut out_exp,
                )
            };
            assert_eq!(
                dq_rc, AVF_ERR_CANCELLED,
                "dequeue must observe AVF_ERR_CANCELLED triggered during lock_fn"
            );
        }

        // 2. Normal scaling ingestion (8x8 -> 4x4) delivers exact scaled pixels and metadata.
        {
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(4, 4);
            let cv_buf = CvPixelBufferGuard::create(8, 8, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
            let solid = [0x24u8, 0x48, 0x6C, 0xFF];
            cv_buf.populate_bgra_rows(8, 8, |_, _| solid);

            let ingest_rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                cv_buf.as_ptr(),
                123_456,
                789,
                real_lock_fn,
                real_unlock_fn,
            );
            assert_eq!(ingest_rc, AVF_OK);

            let mut out_buf = [0u8; 64];
            let mut out_len: c_uint = 0;
            let mut out_w: c_uint = 0;
            let mut out_h: c_uint = 0;
            let mut out_seq: u64 = 0;
            let mut out_ts: u64 = 0;
            let mut out_exp: u64 = 0;
            // SAFETY: `cam` is live and all out-pointers are valid stack locals.
            let dq_rc = unsafe {
                sys::avf_camera_dequeue_timeout(
                    cam.as_ptr(),
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len() as c_uint,
                    &mut out_len,
                    &mut out_w,
                    &mut out_h,
                    &mut out_seq,
                    &mut out_ts,
                    &mut out_exp,
                )
            };
            assert_eq!(dq_rc, AVF_OK);
            assert_eq!(out_len, 4 * 4 * 4);
            assert_eq!(out_w, 4);
            assert_eq!(out_h, 4);
            assert_eq!(out_seq, 1);
            assert_eq!(out_ts, 123_456);
            assert_eq!(out_exp, 789);
            assert_eq!(out_buf.as_slice(), solid.repeat(4 * 4).as_slice());
        }

        // 3. Same-size padded ingestion (5x4 -> 5x4) copies active rows without stride leakage.
        {
            const W: usize = 5;
            const H: usize = 4;
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(W as u32, H as u32);
            let cv_buf = CvPixelBufferGuard::create(W, H, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);

            let mut expected = Vec::with_capacity(W * H * 4);
            for y in 0..H {
                for x in 0..W {
                    expected.extend_from_slice(&[x as u8, y as u8, 0xA5, 0xFF]);
                }
            }
            cv_buf.populate_bgra_rows(W, H, |x, y| [x as u8, y as u8, 0xA5, 0xFF]);

            let ingest_rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                cv_buf.as_ptr(),
                42_000,
                15,
                real_lock_fn,
                real_unlock_fn,
            );
            assert_eq!(ingest_rc, AVF_OK);

            let mut out_buf = [0u8; W * H * 4];
            let mut out_len: c_uint = 0;
            let mut out_w: c_uint = 0;
            let mut out_h: c_uint = 0;
            let mut out_seq: u64 = 0;
            let mut out_ts: u64 = 0;
            let mut out_exp: u64 = 0;
            // SAFETY: `cam` is live and all out-pointers are valid stack locals.
            let dq_rc = unsafe {
                sys::avf_camera_dequeue_timeout(
                    cam.as_ptr(),
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len() as c_uint,
                    &mut out_len,
                    &mut out_w,
                    &mut out_h,
                    &mut out_seq,
                    &mut out_ts,
                    &mut out_exp,
                )
            };
            assert_eq!(dq_rc, AVF_OK);
            assert_eq!(out_len, (W * H * 4) as u32);
            assert_eq!(out_w, W as u32);
            assert_eq!(out_h, H as u32);
            assert_eq!(out_seq, 1);
            assert_eq!(out_buf.as_slice(), expected.as_slice());
        }

        // 4. `avf_camera_stop` invoked during `lock_fn` discards the stale frame.
        {
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(4, 4);
            let cv_buf = CvPixelBufferGuard::create(8, 8, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
            cv_buf.populate_bgra_rows(8, 8, |_, _| [0x77, 0x88, 0x99, 0xFF]);

            HOOK_CAM_PTR.store(cam.as_ptr(), Ordering::SeqCst);
            let ingest_rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                cv_buf.as_ptr(),
                99_999,
                100,
                stop_during_lock_fn,
                real_unlock_fn,
            );
            HOOK_CAM_PTR.store(ptr::null_mut(), Ordering::SeqCst);

            assert_eq!(
                ingest_rc, AVF_ERR_STOPPED,
                "ingest must discard stale frame when stopped during lock/scale"
            );

            let mut out_buf = [0u8; 64];
            let mut out_len: c_uint = 0;
            let mut out_w: c_uint = 0;
            let mut out_h: c_uint = 0;
            let mut out_seq: u64 = 0;
            let mut out_ts: u64 = 0;
            let mut out_exp: u64 = 0;
            // SAFETY: `cam` is live and all out-pointers are valid stack locals.
            let dq_rc = unsafe {
                sys::avf_camera_dequeue_timeout(
                    cam.as_ptr(),
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len() as c_uint,
                    &mut out_len,
                    &mut out_w,
                    &mut out_h,
                    &mut out_seq,
                    &mut out_ts,
                    &mut out_exp,
                )
            };
            assert_eq!(
                dq_rc, AVF_ERR_STOPPED,
                "dequeue must return AVF_ERR_STOPPED rather than delivering a stale frame"
            );
        }
    }

    #[test]
    fn scaled_ingest_enforces_limits_and_reports_errors() {
        // Source, target, dimension ceiling, byte budget, expected result.
        for ((sw, sh), (tw, th), (mw, mh), budget, expected) in [
            ((160, 120), (158, 118), (160, 120), 76_800, AVF_OK),
            ((8, 8), (16, 16), (4, 8), 1024, AVF_ERR_LIMIT),
            ((1024, 1), (1, 1024), (1024, 1024), 4096, AVF_ERR_LIMIT),
            ((1, 2048), (2048, 1), (2048, 2048), 1_048_576, AVF_OK),
        ] {
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(tw, th);
            cam.set_limits(mw, mh, budget);
            let source = CvPixelBufferGuard::create(sw, sh, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
            let pixel = [0x11, 0x22, 0x33, 0xFF];
            source.populate_bgra_rows(sw, sh, |_, _| pixel);
            let rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                source.as_ptr(),
                123_000,
                0,
                real_lock_fn,
                real_unlock_fn,
            );
            assert_eq!(rc, expected, "{sw}x{sh} -> {tw}x{th}, budget={budget}");

            let mut backend = AvfBackend::new();
            backend.cam = cam.into_raw();
            backend.frame_buf = vec![0; tw as usize * th as usize * 4];
            backend.timeout = Some(Duration::ZERO);
            if expected == AVF_OK {
                let frame = backend.dequeue().unwrap();
                assert_eq!((frame.width, frame.height), (tw, th));
                assert_eq!(frame.data, pixel.repeat(tw as usize * th as usize));
            } else {
                assert!(matches!(
                    backend.dequeue(),
                    Err(CameraError::DecodeError(_))
                ));
            }
        }
    }

    #[test]
    fn ingest_charges_source_stride_to_byte_budget() {
        for (stride, expected) in [(128, AVF_OK), (512, AVF_ERR_LIMIT)] {
            let (_fmt, _dev, _session, cam) = create_started_mock_cam(16, 16);
            cam.set_limits(16, 16, 4096);
            let source = CvPixelBufferGuard::create_with_stride(16, 16, stride);
            source.populate_bgra_rows(16, 16, |_, _| [0x11, 0x22, 0x33, 0xFF]);
            let rc = run_ingest_with_watchdog(
                cam.as_ptr(),
                source.as_ptr(),
                0,
                0,
                real_lock_fn,
                real_unlock_fn,
            );
            assert_eq!(rc, expected, "stride={stride}");
        }
    }

    #[test]
    fn copy_cv_pixel_buffer_with_scratch_reuses_vimage_temp_buf_and_zeroes_tail() {
        let cv_buf = CvPixelBufferGuard::create(16, 16, K_CV_PIXEL_FORMAT_TYPE_32_BGRA);
        let solid = [0x33u8, 0x66, 0x99, 0xFF];
        cv_buf.populate_bgra_rows(16, 16, |_, _| solid);

        let mut io = CBufferGuard::empty();
        let mut scratch = VimageScratchGuard::empty();
        let mut out_len: u32 = 0;

        // SAFETY: Valid 16x16 BGRA32 pixel buffer scaled down to 8x8 with persistent scratch.
        let rc1 = unsafe {
            avf_copy_cv_pixel_buffer_bgra_with_scratch(
                cv_buf.as_ptr(),
                8,
                8,
                &mut io.ptr,
                &mut io.cap,
                &mut out_len,
                &mut scratch.buf,
                &mut scratch.cap,
                real_lock_fn,
                real_unlock_fn,
            )
        };
        assert_eq!(rc1, AVF_OK);
        assert_eq!(out_len, 8 * 8 * 4);
        assert!(io.cap >= out_len);
        assert_eq!(
            io.as_slice(out_len as usize),
            solid.repeat(8 * 8).as_slice()
        );

        let first_scratch_buf = scratch.buf;
        let first_scratch_cap = scratch.cap;
        if first_scratch_cap > 0 {
            assert!(
                !first_scratch_buf.is_null(),
                "non-zero vimage_cap must have a valid scratch pointer"
            );
        }

        // Second frame with different pixel values reuses `io` and `scratch` without reallocating.
        let solid2 = [0xAAu8, 0xBB, 0xCC, 0xFF];
        cv_buf.populate_bgra_rows(16, 16, |_, _| solid2);
        out_len = 0;

        // SAFETY: Reuses `io` and `scratch` across frames.
        let rc2 = unsafe {
            avf_copy_cv_pixel_buffer_bgra_with_scratch(
                cv_buf.as_ptr(),
                8,
                8,
                &mut io.ptr,
                &mut io.cap,
                &mut out_len,
                &mut scratch.buf,
                &mut scratch.cap,
                real_lock_fn,
                real_unlock_fn,
            )
        };
        assert_eq!(rc2, AVF_OK);
        assert_eq!(out_len, 8 * 8 * 4);
        assert_eq!(
            io.as_slice(out_len as usize),
            solid2.repeat(8 * 8).as_slice()
        );
        assert_eq!(
            scratch.cap, first_scratch_cap,
            "vimage_cap must stay stable across identically-sized frames"
        );
        assert_eq!(
            scratch.buf, first_scratch_buf,
            "vimage_buf pointer must be reused across frames"
        );
    }
}
