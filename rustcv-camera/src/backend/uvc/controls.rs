//! UVC Camera Terminal (CT) and Processing Unit (PU) hardware controls mapped to [`CameraControls`].

use std::io;
use std::time::Duration;

use nusb::transfer::{Control, ControlType, Recipient, TransferError};
use nusb::Interface;

use super::descriptor::{UvcCameraTerminal, UvcProcessingUnit};
use crate::error::{CameraError, Result};
use crate::hal::CameraControls;

/// UVC class-specific control request: `SET_CUR`.
const UVC_SET_CUR: u8 = 0x01;
/// UVC class-specific control request: `GET_CUR`.
const UVC_GET_CUR: u8 = 0x81;
/// UVC class-specific control request: `GET_MIN`.
const UVC_GET_MIN: u8 = 0x82;
/// UVC class-specific control request: `GET_MAX`.
const UVC_GET_MAX: u8 = 0x83;
/// UVC class-specific control request: `GET_RES`.
const UVC_GET_RES: u8 = 0x84;

/// Camera Terminal control selector: Auto-Exposure Mode (`CT_AE_MODE_CONTROL`, 1 byte).
const CT_AE_MODE_CONTROL: u8 = 0x02;
/// Camera Terminal control selector: Exposure Time Absolute (`CT_EXPOSURE_TIME_ABSOLUTE_CONTROL`, 4 bytes in 100µs).
const CT_EXPOSURE_TIME_ABSOLUTE_CONTROL: u8 = 0x04;
/// Camera Terminal control selector: Focus Absolute (`CT_FOCUS_ABSOLUTE_CONTROL`, 2 bytes).
const CT_FOCUS_ABSOLUTE_CONTROL: u8 = 0x06;
/// Camera Terminal control selector: Focus Auto (`CT_FOCUS_AUTO_CONTROL`, 1 byte).
const CT_FOCUS_AUTO_CONTROL: u8 = 0x08;

/// Processing Unit control selector: Gain (`PU_GAIN_CONTROL`, 2 bytes).
const PU_GAIN_CONTROL: u8 = 0x04;
/// Processing Unit control selector: White Balance Temperature (`PU_WHITE_BALANCE_TEMPERATURE_CONTROL`, 2 bytes).
const PU_WHITE_BALANCE_TEMPERATURE_CONTROL: u8 = 0x0A;
/// Processing Unit control selector: White Balance Temperature Auto (`PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL`, 1 byte).
const PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL: u8 = 0x0B;

/// Camera Terminal `bmControls` bit positions (UVC 1.1 Table 3-6).
const CT_BIT_AE_MODE: u32 = 1 << 1;
const CT_BIT_EXPOSURE_ABS: u32 = 1 << 3;
const CT_BIT_FOCUS_ABS: u32 = 1 << 5;
const CT_BIT_FOCUS_AUTO: u32 = 1 << 17;

/// Processing Unit `bmControls` bit positions (UVC 1.1 Table 3-8).
const PU_BIT_WB_TEMP: u32 = 1 << 6;
const PU_BIT_GAIN: u32 = 1 << 9;
const PU_BIT_WB_TEMP_AUTO: u32 = 1 << 12;

/// Auto-exposure mode flags (`CT_AE_MODE_CONTROL`).
const AE_MODE_MANUAL: u8 = 0x01;
const AE_MODE_AUTO: u8 = 0x02;
const AE_MODE_APERTURE_PRIORITY: u8 = 0x08;

/// Timeout for synchronous USB control transfers.
const CONTROL_TIMEOUT: Duration = Duration::from_millis(500);

/// Hardware controls implementation for a claimed UVC VideoControl interface.
pub(crate) struct UvcControls {
    vc_interface: Interface,
    vc_interface_num: u8,
    camera_terminal: Option<UvcCameraTerminal>,
    processing_unit: Option<UvcProcessingUnit>,
}

impl UvcControls {
    pub(crate) fn new(
        vc_interface: Interface,
        vc_interface_num: u8,
        camera_terminal: Option<UvcCameraTerminal>,
        processing_unit: Option<UvcProcessingUnit>,
    ) -> Self {
        Self {
            vc_interface,
            vc_interface_num,
            camera_terminal,
            processing_unit,
        }
    }

    fn require_ct(&self, bit: u32, name: &str) -> Result<u8> {
        match self.camera_terminal {
            Some(ct) if (ct.controls_bitmap & bit) != 0 => Ok(ct.terminal_id),
            _ => Err(CameraError::ControlNotSupported(format!(
                "UVC Camera Terminal does not advertise {name}"
            ))),
        }
    }

    fn require_pu(&self, bit: u32, name: &str) -> Result<u8> {
        match self.processing_unit {
            Some(pu) if (pu.controls_bitmap & bit) != 0 => Ok(pu.unit_id),
            _ => Err(CameraError::ControlNotSupported(format!(
                "UVC Processing Unit does not advertise {name}"
            ))),
        }
    }

    fn map_transfer_err(err: TransferError, name: &str) -> CameraError {
        match err {
            TransferError::Stall => {
                CameraError::ControlNotSupported(format!("UVC device stalled on {name}"))
            }
            TransferError::Disconnected => {
                CameraError::Disconnected(format!("UVC device disconnected during {name}"))
            }
            other => CameraError::Io(io::Error::other(format!("UVC control {name}: {other}"))),
        }
    }

    fn w_index(&self, entity_id: u8) -> u16 {
        (u16::from(entity_id) << 8) | u16::from(self.vc_interface_num)
    }

    fn get_bytes(
        &self,
        entity_id: u8,
        selector: u8,
        request: u8,
        buf: &mut [u8],
        name: &str,
    ) -> Result<()> {
        let ctrl = Control {
            control_type: ControlType::Class,
            recipient: Recipient::Interface,
            request,
            value: u16::from(selector) << 8,
            index: self.w_index(entity_id),
        };
        let n = self
            .vc_interface
            .control_in_blocking(ctrl, buf, CONTROL_TIMEOUT)
            .map_err(|e| Self::map_transfer_err(e, name))?;
        if n < buf.len() {
            return Err(CameraError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "short UVC control read for {name} ({n} < {} bytes)",
                    buf.len()
                ),
            )));
        }
        Ok(())
    }

    fn set_bytes(&self, entity_id: u8, selector: u8, data: &[u8], name: &str) -> Result<()> {
        let ctrl = Control {
            control_type: ControlType::Class,
            recipient: Recipient::Interface,
            request: UVC_SET_CUR,
            value: u16::from(selector) << 8,
            index: self.w_index(entity_id),
        };
        self.vc_interface
            .control_out_blocking(ctrl, data, CONTROL_TIMEOUT)
            .map_err(|e| Self::map_transfer_err(e, name))?;
        Ok(())
    }

    fn get_u8(&self, entity_id: u8, selector: u8, request: u8, name: &str) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.get_bytes(entity_id, selector, request, &mut buf, name)?;
        Ok(buf[0])
    }

    fn get_u16(&self, entity_id: u8, selector: u8, request: u8, name: &str) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.get_bytes(entity_id, selector, request, &mut buf, name)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn get_u32(&self, entity_id: u8, selector: u8, request: u8, name: &str) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.get_bytes(entity_id, selector, request, &mut buf, name)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn query_u16_range(&self, entity_id: u8, selector: u8, name: &str) -> Result<(u16, u16, u16)> {
        let min = self.get_u16(entity_id, selector, UVC_GET_MIN, name)?;
        let max = self.get_u16(entity_id, selector, UVC_GET_MAX, name)?;
        let res = self
            .get_u16(entity_id, selector, UVC_GET_RES, name)
            .unwrap_or(1)
            .max(1);
        Ok((min, max, res))
    }

    fn query_u32_range(&self, entity_id: u8, selector: u8, name: &str) -> Result<(u32, u32, u32)> {
        let min = self.get_u32(entity_id, selector, UVC_GET_MIN, name)?;
        let max = self.get_u32(entity_id, selector, UVC_GET_MAX, name)?;
        let res = self
            .get_u32(entity_id, selector, UVC_GET_RES, name)
            .unwrap_or(1)
            .max(1);
        Ok((min, max, res))
    }
}

/// Clamp `target` into `[min, max]` and snap to `min + k * step.max(1)`.
fn snap_u32(target: u32, min: u32, max: u32, step: u32) -> u32 {
    if min >= max {
        return min;
    }
    let clamped = target.clamp(min, max);
    let step = step.max(1);
    let offset = clamped - min;
    let max_steps = (max - min) / step;
    let k = ((u64::from(offset) + u64::from(step) / 2) / u64::from(step)).min(u64::from(max_steps));
    min + (k as u32) * step
}

/// Map normalized `[0.0, 1.0]` into `[min, max]` snapped to `step.max(1)`.
fn snap_norm_u16(norm: f32, min: u16, max: u16, step: u16) -> u16 {
    if min >= max {
        return min;
    }
    let n = if norm.is_finite() {
        f64::from(norm).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let span = f64::from(max) - f64::from(min);
    let target = (f64::from(min) + span * n).round() as u32;
    snap_u32(target, u32::from(min), u32::from(max), u32::from(step)) as u16
}

/// Normalize a `u16` hardware reading into `[0.0, 1.0]`.
fn normalize_u16(cur: u16, min: u16, max: u16) -> f32 {
    if max <= min {
        return 0.0;
    }
    let clamped = cur.clamp(min, max);
    (f32::from(clamped - min) / f32::from(max - min)).clamp(0.0, 1.0)
}

impl CameraControls for UvcControls {
    fn set_auto_exposure(&mut self, enabled: bool) -> Result<()> {
        let ct = self.require_ct(CT_BIT_AE_MODE, "auto_exposure")?;
        if enabled {
            // Try Aperture Priority (most common UVC auto-exposure mode), then Auto mode.
            if self
                .set_bytes(
                    ct,
                    CT_AE_MODE_CONTROL,
                    &[AE_MODE_APERTURE_PRIORITY],
                    "auto_exposure",
                )
                .is_ok()
            {
                return Ok(());
            }
            self.set_bytes(ct, CT_AE_MODE_CONTROL, &[AE_MODE_AUTO], "auto_exposure")
        } else {
            self.set_bytes(ct, CT_AE_MODE_CONTROL, &[AE_MODE_MANUAL], "auto_exposure")
        }
    }

    fn auto_exposure(&self) -> Result<bool> {
        let ct = self.require_ct(CT_BIT_AE_MODE, "auto_exposure")?;
        let mode = self.get_u8(ct, CT_AE_MODE_CONTROL, UVC_GET_CUR, "auto_exposure")?;
        Ok((mode & (AE_MODE_AUTO | AE_MODE_APERTURE_PRIORITY)) != 0)
    }

    fn set_exposure_us(&mut self, exposure_us: u32) -> Result<()> {
        let ct = self.require_ct(CT_BIT_EXPOSURE_ABS, "exposure_us")?;
        let (min, max, res) =
            self.query_u32_range(ct, CT_EXPOSURE_TIME_ABSOLUTE_CONTROL, "exposure_us")?;
        if self.require_ct(CT_BIT_AE_MODE, "auto_exposure").is_ok() {
            let _ = self.set_bytes(ct, CT_AE_MODE_CONTROL, &[AE_MODE_MANUAL], "auto_exposure");
        }
        // UVC Exposure Time (Absolute) uses 100-microsecond units.
        let units = (u64::from(exposure_us) + 50) / 100;
        let snapped = snap_u32(units.min(u64::from(u32::MAX)) as u32, min, max, res);
        self.set_bytes(
            ct,
            CT_EXPOSURE_TIME_ABSOLUTE_CONTROL,
            &snapped.to_le_bytes(),
            "exposure_us",
        )
    }

    fn exposure_us(&self) -> Result<u32> {
        let ct = self.require_ct(CT_BIT_EXPOSURE_ABS, "exposure_us")?;
        let units = self.get_u32(
            ct,
            CT_EXPOSURE_TIME_ABSOLUTE_CONTROL,
            UVC_GET_CUR,
            "exposure_us",
        )?;
        Ok(units.saturating_mul(100))
    }

    fn set_gain(&mut self, gain: f32) -> Result<()> {
        let pu = self.require_pu(PU_BIT_GAIN, "gain")?;
        let (min, max, res) = self.query_u16_range(pu, PU_GAIN_CONTROL, "gain")?;
        let raw = snap_norm_u16(gain, min, max, res);
        self.set_bytes(pu, PU_GAIN_CONTROL, &raw.to_le_bytes(), "gain")
    }

    fn gain(&self) -> Result<f32> {
        let pu = self.require_pu(PU_BIT_GAIN, "gain")?;
        let (min, max, _) = self.query_u16_range(pu, PU_GAIN_CONTROL, "gain")?;
        let cur = self.get_u16(pu, PU_GAIN_CONTROL, UVC_GET_CUR, "gain")?;
        Ok(normalize_u16(cur, min, max))
    }

    fn set_auto_focus(&mut self, enabled: bool) -> Result<()> {
        let ct = self.require_ct(CT_BIT_FOCUS_AUTO, "auto_focus")?;
        self.set_bytes(
            ct,
            CT_FOCUS_AUTO_CONTROL,
            &[u8::from(enabled)],
            "auto_focus",
        )
    }

    fn set_focus(&mut self, focus: f32) -> Result<()> {
        let ct = self.require_ct(CT_BIT_FOCUS_ABS, "focus")?;
        let (min, max, res) = self.query_u16_range(ct, CT_FOCUS_ABSOLUTE_CONTROL, "focus")?;
        if self.require_ct(CT_BIT_FOCUS_AUTO, "auto_focus").is_ok() {
            let _ = self.set_bytes(ct, CT_FOCUS_AUTO_CONTROL, &[0], "auto_focus");
        }
        let raw = snap_norm_u16(focus, min, max, res);
        self.set_bytes(ct, CT_FOCUS_ABSOLUTE_CONTROL, &raw.to_le_bytes(), "focus")
    }

    fn set_auto_white_balance(&mut self, enabled: bool) -> Result<()> {
        let pu = self.require_pu(PU_BIT_WB_TEMP_AUTO, "auto_white_balance")?;
        self.set_bytes(
            pu,
            PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL,
            &[u8::from(enabled)],
            "auto_white_balance",
        )
    }

    fn set_white_balance_kelvin(&mut self, kelvin: u32) -> Result<()> {
        let pu = self.require_pu(PU_BIT_WB_TEMP, "white_balance_kelvin")?;
        let (min, max, res) = self.query_u16_range(
            pu,
            PU_WHITE_BALANCE_TEMPERATURE_CONTROL,
            "white_balance_kelvin",
        )?;
        if self
            .require_pu(PU_BIT_WB_TEMP_AUTO, "auto_white_balance")
            .is_ok()
        {
            let _ = self.set_bytes(
                pu,
                PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL,
                &[0],
                "auto_white_balance",
            );
        }
        let clamped_k = snap_u32(
            kelvin.min(u32::from(u16::MAX)),
            u32::from(min),
            u32::from(max),
            u32::from(res),
        ) as u16;
        self.set_bytes(
            pu,
            PU_WHITE_BALANCE_TEMPERATURE_CONTROL,
            &clamped_k.to_le_bytes(),
            "white_balance_kelvin",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uvc_control_snapping_and_normalization_handle_edges() {
        assert_eq!(snap_u32(55, 10, 100, 10), 60);
        assert_eq!(snap_u32(54, 10, 100, 10), 50);
        assert_eq!(snap_u32(0, 10, 100, 10), 10);
        assert_eq!(snap_u32(999, 10, 100, 10), 100);
        assert_eq!(snap_u32(50, 20, 20, 1), 20);

        assert_eq!(snap_norm_u16(0.0, 2800, 6500, 10), 2800);
        assert_eq!(snap_norm_u16(1.0, 2800, 6500, 10), 6500);
        assert_eq!(snap_norm_u16(f32::NAN, 10, 100, 5), 10);
        assert!((normalize_u16(55, 10, 100) - 0.5).abs() < 1e-6);
        assert_eq!(normalize_u16(50, 50, 50), 0.0);
    }

    #[test]
    fn uvc_1_1_ct_and_pu_control_bitmasks_match_spec_tables() {
        // UVC 1.1 Table 3-6 (Camera Terminal Descriptor bmControls):
        // D1 = Auto-Exposure Mode, D3 = Exposure Time (Absolute),
        // D5 = Focus (Absolute), D17 = Focus, Auto.
        assert_eq!(CT_BIT_AE_MODE, 1 << 1);
        assert_eq!(CT_BIT_EXPOSURE_ABS, 1 << 3);
        assert_eq!(CT_BIT_FOCUS_ABS, 1 << 5);
        assert_eq!(CT_BIT_FOCUS_AUTO, 1 << 17);

        // UVC 1.1 Table 3-8 (Processing Unit Descriptor bmControls):
        // D6 = White Balance Temperature, D9 = Gain, D12 = White Balance Temperature, Auto.
        assert_eq!(PU_BIT_WB_TEMP, 1 << 6);
        assert_eq!(PU_BIT_GAIN, 1 << 9);
        assert_eq!(PU_BIT_WB_TEMP_AUTO, 1 << 12);
    }
}
