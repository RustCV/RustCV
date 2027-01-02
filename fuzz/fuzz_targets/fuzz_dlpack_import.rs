#![no_main]

use std::ffi::c_void;

use libfuzzer_sys::fuzz_target;
use rustcv::core::dlpack::{
    mat_from_dl_tensor_with_max_bytes, mat_view_from_dl_tensor, validate_cpu_dl_tensor,
    DLDataType, DLDevice, DLDeviceType, DLTensor,
};
use rustcv::core::mat::TensorLayout;

fn elem_byte_size(dtype: DLDataType) -> Option<usize> {
    if dtype.lanes != 1 {
        return None;
    }
    match (dtype.code, dtype.bits) {
        (1, 8) => Some(1),
        (1, 16) | (0, 16) | (2, 16) => Some(2),
        (2, 32) => Some(4),
        _ => None,
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }

    let layout = if (data[0] & 1) == 0 {
        TensorLayout::Hwc
    } else {
        TensorLayout::Chw
    };
    let device_type = DLDeviceType(i32::from(data[1] % 4));
    let dtype = DLDataType {
        code: data[2] % 8,
        bits: match data[3] % 4 {
            0 => 8,
            1 => 16,
            2 => 32,
            _ => 64,
        },
        lanes: if (data[4] & 1) == 0 { 1 } else { 2 },
    };
    let ndim = i32::from(data[5] % 7) - 1; // -1..=5
    let use_strides = (data[6] & 1) != 0;
    let byte_offset = u64::from(data[7]);

    let mut shape = [0i64; 4];
    let mut strides = [0i64; 4];
    for i in 0..4 {
        let b = data.get(8 + i).copied().unwrap_or(0);
        shape[i] = i64::from(b % 10) - 1; // -1..=8
        let sb = data.get(12 + i).copied().unwrap_or(0);
        strides[i] = i64::from(sb % 18) - 2; // -2..=15
    }

    // Backing buffer is 8 KiB so small valid tensors can execute real import paths safely.
    let backing = vec![0x5Au8; 8192];
    let tensor = DLTensor {
        data: backing.as_ptr() as *mut c_void,
        device: DLDevice {
            device_type,
            device_id: 0,
        },
        ndim,
        dtype,
        shape: shape.as_mut_ptr(),
        strides: if use_strides {
            strides.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        },
        byte_offset,
    };

    // Guard backing buffer coverage before calling unsafe import APIs.
    let is_safe_to_read = (|| -> bool {
        if device_type != DLDeviceType::CPU || !(2..=4).contains(&ndim) {
            return false;
        }
        let Some(elem_size) = elem_byte_size(dtype) else {
            return false;
        };
        let n = ndim as usize;
        for &d in &shape[..n] {
            if d <= 0 {
                return false;
            }
        }
        let mut eff_strides = [0usize; 4];
        if use_strides {
            for i in 0..n {
                if strides[i] < 0 {
                    return false;
                }
                eff_strides[i] = strides[i] as usize;
            }
        } else {
            let mut acc = 1usize;
            for i in (0..n).rev() {
                eff_strides[i] = acc;
                let Some(next) = acc.checked_mul(shape[i] as usize) else {
                    return false;
                };
                acc = next;
            }
        }
        let mut max_off = 0usize;
        for i in 0..n {
            let Some(span) = (shape[i] as usize - 1).checked_mul(eff_strides[i]) else {
                return false;
            };
            let Some(next) = max_off.checked_add(span) else {
                return false;
            };
            max_off = next;
        }
        let Some(bytes) = max_off.checked_add(1).and_then(|e| e.checked_mul(elem_size)) else {
            return false;
        };
        (byte_offset as usize)
            .checked_add(bytes)
            .is_some_and(|total| total <= backing.len())
    })();

    if is_safe_to_read {
        // SAFETY: `shape` and optional `strides` hold 4 valid `i64` entries, and `backing`
        // fully covers `byte_offset + tensor_span`.
        unsafe {
            let _ = validate_cpu_dl_tensor(&tensor);
            let _ = mat_view_from_dl_tensor(&tensor, layout);
            let _ = mat_from_dl_tensor_with_max_bytes(&tensor, layout, 256 * 1024);
        }
    } else if !(2..=4).contains(&ndim) || device_type != DLDeviceType::CPU || elem_byte_size(dtype).is_none() {
        // Exercise early rejection paths that never dereference `tensor.data`.
        // SAFETY: `shape` and `strides` point to initialized `[i64; 4]` arrays.
        unsafe {
            let _ = validate_cpu_dl_tensor(&tensor);
        }
    }
});
