use std::cell::RefCell;

use crate::error::{CameraError, Result};

use super::control_helpers::*;

#[test]
fn snap_clamped_control_value_clamps_and_aligns_to_step_without_overflow() {
    // Normal in-range values (already aligned and unaligned rounding to nearest step).
    assert_eq!(snap_clamped_control_value(100, 0, 200, 10), 100);
    assert_eq!(snap_clamped_control_value(104, 0, 200, 10), 100);
    assert_eq!(snap_clamped_control_value(106, 0, 200, 10), 110);
    assert_eq!(snap_clamped_control_value(3, 0, 100, 7), 0);
    assert_eq!(snap_clamped_control_value(4, 0, 100, 7), 7);

    // Unaligned `max` must never be exceeded when snapping.
    // For [0, 100] with step 7, largest valid aligned value is 14 * 7 = 98.
    assert_eq!(snap_clamped_control_value(97, 0, 100, 7), 98);
    assert_eq!(snap_clamped_control_value(99, 0, 100, 7), 98);
    assert_eq!(snap_clamped_control_value(100, 0, 100, 7), 98);
    assert_eq!(snap_clamped_control_value(500, 0, 100, 7), 98);

    // White-balance Kelvin range [2800, 6500], step 100.
    assert_eq!(snap_clamped_control_value(2000, 2800, 6500, 100), 2800);
    assert_eq!(snap_clamped_control_value(4549, 2800, 6500, 100), 4500);
    assert_eq!(snap_clamped_control_value(4551, 2800, 6500, 100), 4600);
    assert_eq!(snap_clamped_control_value(6500, 2800, 6500, 100), 6500);
    assert_eq!(snap_clamped_control_value(7000, 2800, 6500, 100), 6500);

    // Below `min` and above `max`.
    assert_eq!(snap_clamped_control_value(-500, 10, 100, 5), 10);
    assert_eq!(snap_clamped_control_value(500, 10, 100, 5), 100);

    // Negative `CameraControl_Exposure` range [-13, -1].
    assert_eq!(snap_clamped_control_value(-7, -13, -1, 1), -7);
    assert_eq!(snap_clamped_control_value(-20, -13, -1, 1), -13);
    assert_eq!(snap_clamped_control_value(0, -13, -1, 1), -1);
    assert_eq!(snap_clamped_control_value(-5, -13, -1, 3), -4);
    assert_eq!(snap_clamped_control_value(-6, -13, -1, 3), -7);
    assert_eq!(snap_clamped_control_value(0, -13, -1, 3), -1);

    // Degenerate `step <= 0` treats step as 1.
    assert_eq!(snap_clamped_control_value(42, 0, 100, 0), 42);
    assert_eq!(snap_clamped_control_value(42, 0, 100, -5), 42);
    assert_eq!(snap_clamped_control_value(200, 0, 100, 0), 100);
    assert_eq!(snap_clamped_control_value(-5, 0, 100, -1), 0);

    // Degenerate `min >= max` does not panic.
    assert_eq!(snap_clamped_control_value(50, 42, 42, 5), 42);
    assert_eq!(snap_clamped_control_value(0, 42, 42, 0), 42);
    assert_eq!(snap_clamped_control_value(50, 100, 50, 5), 100);

    // Full `i32::MIN..=i32::MAX` range and extreme `i64` targets must not overflow.
    assert_eq!(
        snap_clamped_control_value(i64::from(i32::MAX) + 10_000, i32::MIN, i32::MAX, 1),
        i32::MAX
    );
    assert_eq!(
        snap_clamped_control_value(i64::from(i32::MIN) - 10_000, i32::MIN, i32::MAX, 1),
        i32::MIN
    );
    assert_eq!(
        snap_clamped_control_value(i64::MAX, i32::MIN, i32::MAX, 1),
        i32::MAX
    );
    assert_eq!(
        snap_clamped_control_value(i64::MIN, i32::MIN, i32::MAX, 1),
        i32::MIN
    );
    assert_eq!(
        snap_clamped_control_value(0, i32::MIN, i32::MAX, i32::MAX),
        -1
    );
    assert_eq!(
        snap_clamped_control_value(i64::MAX, i32::MIN, i32::MAX, i32::MAX),
        i32::MAX - 1
    );
}

#[test]
fn snap_normalized_control_value_handles_bounds_steps_and_nan() {
    assert_eq!(snap_normalized_control_value(0.0, 0, 255, 5), 0);
    assert_eq!(snap_normalized_control_value(1.0, 0, 255, 5), 255);
    assert_eq!(snap_normalized_control_value(0.5, 0, 250, 5), 125);
    assert_eq!(snap_normalized_control_value(0.5, -100, 100, 10), 0);

    // Step alignment for intermediate normalized values in [0, 255], step 5.
    assert_eq!(snap_normalized_control_value(0.51, 0, 255, 5), 130);
    assert_eq!(snap_normalized_control_value(0.01, 0, 255, 5), 5);
    assert_eq!(snap_normalized_control_value(0.004, 0, 255, 5), 0);

    // Unaligned max (100 with step 7 -> 98).
    assert_eq!(snap_normalized_control_value(1.0, 0, 100, 7), 98);

    // Out-of-range (< 0, > 1) and NaN.
    assert_eq!(snap_normalized_control_value(-1.0, 10, 100, 5), 10);
    assert_eq!(snap_normalized_control_value(2.0, 10, 100, 5), 100);
    assert_eq!(snap_normalized_control_value(f32::NAN, 10, 100, 5), 10);
    assert_eq!(
        snap_normalized_control_value(f32::NEG_INFINITY, 10, 100, 5),
        10
    );
}

#[test]
fn exposure_us_to_v4l2_units_rounds_nearest_100us() {
    assert_eq!(exposure_us_to_v4l2_units(0), 0);
    assert_eq!(exposure_us_to_v4l2_units(49), 0);
    assert_eq!(exposure_us_to_v4l2_units(50), 1);
    assert_eq!(exposure_us_to_v4l2_units(149), 1);
    assert_eq!(exposure_us_to_v4l2_units(150), 2);
    assert_eq!(exposure_us_to_v4l2_units(10_000), 100);
    assert_eq!(exposure_us_to_v4l2_units(u32::MAX), 42_949_673);
}

#[test]
fn set_v4l2_manual_control_safe_preserves_auto_mode_on_unsupported_and_restores_on_failure() {
    // 1. Query fails -> `get_auto`, `set_auto`, and `set_manual` are never called.
    {
        let auto_calls = RefCell::new(Vec::<i32>::new());
        let manual_called = RefCell::new(false);
        let res = set_v4l2_manual_control_safe(
            || Err(CameraError::ControlNotSupported("unsupported".into())),
            || {
                panic!("get_auto_fn must not be called when query fails");
            },
            |mode| {
                auto_calls.borrow_mut().push(mode);
                Ok(())
            },
            |_min, _max, _step| {
                *manual_called.borrow_mut() = true;
                Ok(())
            },
            1,
        );
        assert!(matches!(res, Err(CameraError::ControlNotSupported(_))));
        assert!(auto_calls.borrow().is_empty());
        assert!(!*manual_called.borrow());
    }

    // 2. Query succeeds with `disabled == true` -> `set_auto` and `set_manual` are never called.
    {
        let auto_calls = RefCell::new(Vec::<i32>::new());
        let manual_called = RefCell::new(false);
        let res = set_v4l2_manual_control_safe(
            || Ok((1, 1000, 1, true)),
            || {
                panic!("get_auto_fn must not be called when control is disabled");
            },
            |mode| {
                auto_calls.borrow_mut().push(mode);
                Ok(())
            },
            |_min, _max, _step| {
                *manual_called.borrow_mut() = true;
                Ok(())
            },
            1,
        );
        assert!(matches!(res, Err(CameraError::ControlNotSupported(_))));
        assert!(auto_calls.borrow().is_empty());
        assert!(!*manual_called.borrow());
    }

    // 3. Manual set fails -> `prev_auto` (when Some and != manual_mode_val) is restored.
    {
        let auto_calls = RefCell::new(Vec::<i32>::new());
        let res = set_v4l2_manual_control_safe(
            || Ok((10, 5000, 10, false)),
            || Some(3),
            |mode| {
                auto_calls.borrow_mut().push(mode);
                Ok(())
            },
            |_min, _max, _step| Err(CameraError::Io(std::io::Error::other("write failed"))),
            1,
        );
        assert!(matches!(res, Err(CameraError::Io(_))));
        assert_eq!(*auto_calls.borrow(), vec![1, 3]);
    }

    // 3b. Manual set fails when already in manual mode (`prev_auto == Some(manual_mode_val)`) -> no redundant restore.
    {
        let auto_calls = RefCell::new(Vec::<i32>::new());
        let res = set_v4l2_manual_control_safe(
            || Ok((10, 5000, 10, false)),
            || Some(1),
            |mode| {
                auto_calls.borrow_mut().push(mode);
                Ok(())
            },
            |_min, _max, _step| Err(CameraError::Io(std::io::Error::other("write failed"))),
            1,
        );
        assert!(matches!(res, Err(CameraError::Io(_))));
        assert_eq!(*auto_calls.borrow(), vec![1]);
    }

    // 4. Manual set succeeds -> `prev_auto` is NOT re-enabled and snapped value is passed.
    {
        let auto_calls = RefCell::new(Vec::<i32>::new());
        let written_val = RefCell::new(None);
        let res = set_v4l2_manual_control_safe(
            || Ok((10, 5000, 10, false)),
            || Some(3),
            |mode| {
                auto_calls.borrow_mut().push(mode);
                Ok(())
            },
            |min, max, step| {
                let snapped =
                    snap_clamped_control_value(exposure_us_to_v4l2_units(12_340), min, max, step);
                *written_val.borrow_mut() = Some(snapped);
                Ok(())
            },
            1,
        );
        assert!(res.is_ok());
        assert_eq!(*auto_calls.borrow(), vec![1]);
        assert_eq!(*written_val.borrow(), Some(120));
    }
}

#[test]
fn resolve_windows_auto_control_value_falls_back_to_range_default_and_errors_if_both_fail() {
    // 1. `Get()` succeeds -> returns `cur` without calling `range_fn`.
    let val = resolve_windows_auto_control_value(
        || Ok(-6),
        || -> Result<(i32, i32, i32, i32)> {
            panic!("range_fn must not be called when get_fn succeeds");
        },
    )
    .expect("should return current value from get_fn");
    assert_eq!(val, -6);

    // 2. `Get()` fails on `CameraControl_Exposure` `[-13, -1]` -> returns snapped `def` (NOT `0`).
    let exp_def = resolve_windows_auto_control_value(
        || Err(CameraError::ControlNotSupported("Get failed".into())),
        || Ok((-13, -1, 1, -5)),
    )
    .expect("should fall back to exposure range default");
    assert_eq!(exp_def, -5);
    assert_ne!(exp_def, 0);

    // Out-of-range/unaligned default in `CameraControl_Exposure` `[-13, -1]` still snaps inside range.
    let exp_clamped = resolve_windows_auto_control_value(
        || Err(CameraError::ControlNotSupported("Get failed".into())),
        || Ok((-13, -1, 2, 0)),
    )
    .expect("should clamp and snap exposure default into [-13, -1]");
    assert_eq!(exp_clamped, -1);

    // 3. `Get()` fails on `VideoProcAmp_WhiteBalance` `[2800, 6500]` -> returns snapped `def` (NOT `0`).
    let wb_def = resolve_windows_auto_control_value(
        || Err(CameraError::ControlNotSupported("Get failed".into())),
        || Ok((2800, 6500, 100, 4630)),
    )
    .expect("should fall back to white balance range default");
    assert_eq!(wb_def, 4600);
    assert_ne!(wb_def, 0);

    // 4. Both `Get()` and `GetRange()` fail -> returns `Err`.
    let both_fail = resolve_windows_auto_control_value(
        || Err(CameraError::ControlNotSupported("Get failed".into())),
        || Err(CameraError::ControlNotSupported("GetRange failed".into())),
    );
    assert!(matches!(
        both_fail,
        Err(CameraError::ControlNotSupported(_))
    ));
}
