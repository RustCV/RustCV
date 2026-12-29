use super::*;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;
use std::sync::OnceLock;

const AVF_ERR_SESSION: c_int = -3;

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
    let cases: [(*const c_char, c_uint, c_uint, &str); 6] = [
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
        fn objc_getClass(name: *const c_char) -> Class;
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
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    extern "C" {
        static NSInvalidArgumentException: Id;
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

    fn sel(name: &CStr) -> Sel {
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

    #[derive(Default)]
    pub struct MockSessionState {
        pub supported_presets: Vec<String>,
        pub checked_presets: Vec<String>,
        pub chosen_preset: Option<String>,
        pub set_preset_calls: usize,
        pub throw_on_set: bool,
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

    // ─── MockCaptureFormat & MockCaptureDevice ───────────────────────────────

    #[derive(Default)]
    pub struct MockFormatState {
        pub auto_vfr_supported: bool,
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DurationOp {
        ResetMinInvalid,
        ResetMaxInvalid,
        SetMin(i64, i32),
        SetMax(i64, i32),
    }

    pub struct MockDeviceState {
        pub lock_succeeds: bool,
        pub lock_count: usize,
        pub unlock_count: usize,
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
                lock_succeeds: true,
                lock_count: 0,
                unlock_count: 0,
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

    unsafe extern "C" fn mock_lock_for_configuration(
        this: Id,
        _cmd: Sel,
        out_err: *mut Id,
    ) -> bool {
        let state = get_state_mut::<MockDeviceState>(this, device_ivar_offset());
        state.lock_count += 1;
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
