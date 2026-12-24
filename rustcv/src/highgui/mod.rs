//! OpenCV-compatible HighGUI window display and keyboard input backed by `minifb`.
//!
//! # Main-Thread Safety
//! All windowing functions in this module ([`imshow`], [`wait_key`], [`is_window_open`],
//! [`destroy_window`], [`destroy_all_windows`]) **must be called from the main thread**.
//! Native windowing toolkits—most notably macOS AppKit / Cocoa—require window creation,
//! rendering, and event polling to execute on the process main thread and may abort or
//! leave windows unresponsive if called from background threads.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use minifb::{Key, KeyRepeat, Window, WindowOptions};

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

/// Key code returned by [`wait_key`] for Backspace.
pub const KEY_BACKSPACE: i32 = 8;
/// Key code returned by [`wait_key`] for Tab.
pub const KEY_TAB: i32 = 9;
/// Key code returned by [`wait_key`] for Enter / Return (and NumPad Enter).
pub const KEY_ENTER: i32 = 13;
/// Key code returned by [`wait_key`] for Escape (and when the last open window is closed).
pub const KEY_ESCAPE: i32 = 27;
/// Key code returned by [`wait_key`] for Space.
pub const KEY_SPACE: i32 = 32;
/// Key code returned by [`wait_key`] for the Left Arrow key (matches OpenCV GTK/X11 `0x51`).
pub const KEY_LEFT: i32 = 81;
/// Key code returned by [`wait_key`] for the Up Arrow key (matches OpenCV GTK/X11 `0x52`).
pub const KEY_UP: i32 = 82;
/// Key code returned by [`wait_key`] for the Right Arrow key (matches OpenCV GTK/X11 `0x53`).
pub const KEY_RIGHT: i32 = 83;
/// Key code returned by [`wait_key`] for the Down Arrow key (matches OpenCV GTK/X11 `0x54`).
pub const KEY_DOWN: i32 = 84;

/// Wrapper pairing a `minifb::Window` with a reusable `0RGB` (`u32`) framebuffer so hot
/// capture loops avoid per-frame multi-megabyte allocations.
struct SendWindow {
    window: Window,
    buffer: Vec<u32>,
    /// Tracks whether `imshow` already pumped events via `update_with_buffer` for the
    /// current iteration so `wait_key` avoids issuing a duplicate `window.update()`.
    frame_presented: bool,
}

// SAFETY: `minifb::Window` holds raw platform window handles (e.g., X11 display pointers on
// Linux) and therefore does not implement `Send`. `SendWindow` is stored exclusively inside
// the process-global `WINDOW_MANAGER: LazyLock<Mutex<...>>`, which serializes all access,
// and every public entry point in this module documents the invariant that HighGUI functions
// must only be invoked from the main thread (required by macOS AppKit / Cocoa). Under that
// main-thread contract the inner `Window` is never transferred across or accessed from
// background threads; `Send` solely satisfies `Mutex`'s static-storage trait bound.
unsafe impl Send for SendWindow {}

static WINDOW_MANAGER: LazyLock<Mutex<HashMap<String, SendWindow>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn lock_manager() -> Result<MutexGuard<'static, HashMap<String, SendWindow>>> {
    WINDOW_MANAGER
        .lock()
        .map_err(|_| RustCvError::Window("window manager mutex poisoned".to_string()))
}

struct DisplayLayout {
    width: usize,
    height: usize,
    pixel_count: usize,
    packed_row: usize,
    min_bytes: usize,
}

fn validate_display_mat(mat: &Mat) -> Result<DisplayLayout> {
    if mat.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "cannot display an empty Mat".to_string(),
        ));
    }
    if mat.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "highgui only supports U8 images, got {:?}",
            mat.elem_type
        )));
    }
    if !matches!(mat.channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: mat.channels,
        });
    }

    let width = mat.cols as usize;
    let height = mat.rows as usize;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| RustCvError::InvalidDimensions("image pixel count overflow".to_string()))?;
    let packed_row = width
        .checked_mul(usize::from(mat.channels))
        .ok_or_else(|| {
            RustCvError::InvalidDimensions("image row byte width overflow".to_string())
        })?;

    if mat.step < packed_row {
        return Err(RustCvError::InvalidDimensions(format!(
            "row stride ({}) is smaller than active row width ({})",
            mat.step, packed_row
        )));
    }

    let min_bytes = (height - 1)
        .checked_mul(mat.step)
        .and_then(|v| v.checked_add(packed_row))
        .ok_or_else(|| {
            RustCvError::InvalidDimensions("strided image buffer size overflow".to_string())
        })?;
    if mat.data.len() < min_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "image buffer too small: got {} bytes, need at least {}",
            mat.data.len(),
            min_bytes
        )));
    }

    Ok(DisplayLayout {
        width,
        height,
        pixel_count,
        packed_row,
        min_bytes,
    })
}

/// Displays a `U8` image matrix in the named window, creating or recreating it as needed.
///
/// Supported formats are 1-channel grayscale, 3-channel BGR, and 4-channel BGRA (alpha
/// channel ignored), with arbitrary row stride padding.
///
/// If an existing window named `winname` was closed by the user or no longer matches the
/// dimensions of `mat`, its stale handle is removed and a fresh window is created while
/// reusing the internal `u32` framebuffer allocation.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns:
/// - [`RustCvError::InvalidDimensions`] if `mat` is empty, has invalid stride, or has a
///   truncated backing buffer.
/// - [`RustCvError::UnsupportedFormat`] if `mat.elem_type != ElementType::U8`.
/// - [`RustCvError::UnsupportedChannels`] if `mat.channels` is not `1`, `3`, or `4`.
/// - [`RustCvError::Window`] if creating or updating the native window fails.
pub fn imshow(winname: &str, mat: &Mat) -> Result<()> {
    let layout = validate_display_mat(mat)?;
    let width = layout.width;
    let height = layout.height;

    let mut manager = lock_manager()?;

    let need_recreate = match manager.get(winname) {
        Some(entry) if entry.window.is_open() => {
            let (win_w, win_h) = entry.window.get_size();
            win_w != width || win_h != height
        }
        _ => true,
    };

    if need_recreate {
        // Remove any closed or dimension-mismatched window before creating the replacement,
        // salvaging its `u32` framebuffer to avoid unnecessary reallocation.
        let mut buffer = manager
            .remove(winname)
            .map(|entry| entry.buffer)
            .unwrap_or_default();

        let mut window = Window::new(
            winname,
            width,
            height,
            WindowOptions {
                resize: true,
                ..WindowOptions::default()
            },
        )
        .map_err(|e| RustCvError::Window(format!("failed to create window '{winname}': {e}")))?;

        // Disable minifb's built-in 60 Hz frame pacing so camera frame sync is not double-throttled.
        window.set_target_fps(0);

        fill_u32_buffer(mat, &layout, &mut buffer);

        window
            .update_with_buffer(&buffer, width, height)
            .map_err(|e| {
                RustCvError::Window(format!("initial update failed for window '{winname}': {e}"))
            })?;

        manager.insert(
            winname.to_string(),
            SendWindow {
                window,
                buffer,
                frame_presented: true,
            },
        );
    } else if let Some(entry) = manager.get_mut(winname) {
        fill_u32_buffer(mat, &layout, &mut entry.buffer);
        entry
            .window
            .update_with_buffer(&entry.buffer, width, height)
            .map_err(|e| {
                RustCvError::Window(format!("window update failed for '{winname}': {e}"))
            })?;
        entry.frame_presented = true;
    }

    Ok(())
}

/// Returns `true` if a window named `winname` is currently registered and still open.
///
/// If the user closed the window, its stale entry is pruned from the manager and `Ok(false)`
/// is returned.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if the global window manager lock is poisoned.
pub fn is_window_open(winname: &str) -> Result<bool> {
    let mut manager = lock_manager()?;
    match manager.get(winname) {
        Some(entry) if entry.window.is_open() => Ok(true),
        Some(_) => {
            manager.remove(winname);
            Ok(false)
        }
        None => Ok(false),
    }
}

/// Polls HighGUI window events and keyboard input, optionally waiting up to `delay` ms.
///
/// # Delay Behavior
/// - `delay <= 1`: Performs an immediate, non-blocking poll without sleeping. OpenCV idioms
///   frequently pass `wait_key(1)` inside video loops, and sleeping 1 ms on macOS coalesces
///   to 2–5 ms and drops camera frames.
/// - `delay > 1`: Polls window events via `window.update()` in short slices (up to 10 ms)
///   for up to `delay` milliseconds, returning immediately as soon as a key is pressed or
///   all windows are closed. Returns `Ok(-1)` immediately if no windows are open.
///
/// # Window Close Behavior
/// Any windows closed by the user (e.g., clicking the title-bar close button) are pruned
/// cleanly from the window manager. If one or more windows were closed during polling and
/// **no open windows remain**, `wait_key` returns `Ok(27)` ([`KEY_ESCAPE`]) so classic
/// `while cap.read(&mut frame)? { imshow(...)?; if wait_key(1)? == 27 { break; } }` loops
/// terminate cleanly when the user closes the window. Multi-window applications can also
/// query individual windows with [`is_window_open`].
///
/// # Key Codes
/// Uses edge-triggered key presses (`KeyRepeat::No`) so holding a key does not spam repeated
/// triggers (such as repeated hot-reloads on Space):
/// - Escape: `27` ([`KEY_ESCAPE`])
/// - Space: `32` ([`KEY_SPACE`])
/// - Enter / NumPad Enter: `13` ([`KEY_ENTER`])
/// - Tab: `9` ([`KEY_TAB`])
/// - Backspace: `8` ([`KEY_BACKSPACE`])
/// - Digits `0`–`9` (top row and NumPad): ASCII `48`–`57` (`b'0'..=b'9'`)
/// - Letters `A`–`Z`: ASCII lowercase `97`–`122` (`b'a'..=b'z'`, e.g., `'q'` is `113`)
/// - Arrow keys Left / Up / Right / Down: `81` / `82` / `83` / `84` ([`KEY_LEFT`], [`KEY_UP`],
///   [`KEY_RIGHT`], [`KEY_DOWN`])
/// - Plus (`=`/`+` and NumPad `+`): ASCII `43` (`b'+'`)
/// - Minus (`-` and NumPad `-`): ASCII `45` (`b'-'`)
/// - No key pressed: `-1`
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if the global window manager lock is poisoned.
pub fn wait_key(delay: i32) -> Result<i32> {
    let mut manager = lock_manager()?;

    match pump_and_poll(&mut manager) {
        PollOutcome::Key(code) => return Ok(code),
        PollOutcome::AllWindowsClosed => return Ok(KEY_ESCAPE),
        PollOutcome::None => {}
    }

    if delay <= 1 || manager.is_empty() {
        return Ok(-1);
    }

    let deadline = Instant::now() + Duration::from_millis(delay as u64);
    const POLL_SLICE: Duration = Duration::from_millis(10);

    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(POLL_SLICE));

        match pump_and_poll(&mut manager) {
            PollOutcome::Key(code) => return Ok(code),
            PollOutcome::AllWindowsClosed => return Ok(KEY_ESCAPE),
            PollOutcome::None => {
                if manager.is_empty() {
                    break;
                }
            }
        }
    }

    Ok(-1)
}

/// Destroys a single named HighGUI window.
///
/// Succeeds as a no-op if `winname` does not exist or has already been closed.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if the global window manager lock is poisoned.
pub fn destroy_window(winname: &str) -> Result<()> {
    let mut manager = lock_manager()?;
    manager.remove(winname);
    Ok(())
}

/// Destroys all currently managed HighGUI windows.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if the global window manager lock is poisoned.
pub fn destroy_all_windows() -> Result<()> {
    let mut manager = lock_manager()?;
    manager.clear();
    Ok(())
}

enum PollOutcome {
    Key(i32),
    AllWindowsClosed,
    None,
}

fn pump_and_poll(manager: &mut HashMap<String, SendWindow>) -> PollOutcome {
    for entry in manager.values_mut() {
        if entry.frame_presented {
            entry.frame_presented = false;
        } else if entry.window.is_open() {
            entry.window.update();
        }
    }

    let before_len = manager.len();
    manager.retain(|_, entry| entry.window.is_open());
    let any_closed = manager.len() < before_len;

    if any_closed && manager.is_empty() {
        return PollOutcome::AllWindowsClosed;
    }

    if let Some(code) = poll_pressed_key(manager) {
        return PollOutcome::Key(code);
    }

    PollOutcome::None
}

fn poll_pressed_key(manager: &HashMap<String, SendWindow>) -> Option<i32> {
    let mut first_key: Option<i32> = None;
    for entry in manager.values() {
        for key in entry.window.get_keys_pressed(KeyRepeat::No) {
            if key == Key::Escape {
                return Some(KEY_ESCAPE);
            }
            if first_key.is_none() {
                first_key = map_key_to_code(key);
            }
        }
    }
    first_key
}

fn map_key_to_code(key: Key) -> Option<i32> {
    match key {
        Key::Escape => Some(KEY_ESCAPE),
        Key::Space => Some(KEY_SPACE),
        Key::Enter | Key::NumPadEnter => Some(KEY_ENTER),
        Key::Tab => Some(KEY_TAB),
        Key::Backspace => Some(KEY_BACKSPACE),
        Key::Key0 | Key::NumPad0 => Some(i32::from(b'0')),
        Key::Key1 | Key::NumPad1 => Some(i32::from(b'1')),
        Key::Key2 | Key::NumPad2 => Some(i32::from(b'2')),
        Key::Key3 | Key::NumPad3 => Some(i32::from(b'3')),
        Key::Key4 | Key::NumPad4 => Some(i32::from(b'4')),
        Key::Key5 | Key::NumPad5 => Some(i32::from(b'5')),
        Key::Key6 | Key::NumPad6 => Some(i32::from(b'6')),
        Key::Key7 | Key::NumPad7 => Some(i32::from(b'7')),
        Key::Key8 | Key::NumPad8 => Some(i32::from(b'8')),
        Key::Key9 | Key::NumPad9 => Some(i32::from(b'9')),
        Key::A => Some(i32::from(b'a')),
        Key::B => Some(i32::from(b'b')),
        Key::C => Some(i32::from(b'c')),
        Key::D => Some(i32::from(b'd')),
        Key::E => Some(i32::from(b'e')),
        Key::F => Some(i32::from(b'f')),
        Key::G => Some(i32::from(b'g')),
        Key::H => Some(i32::from(b'h')),
        Key::I => Some(i32::from(b'i')),
        Key::J => Some(i32::from(b'j')),
        Key::K => Some(i32::from(b'k')),
        Key::L => Some(i32::from(b'l')),
        Key::M => Some(i32::from(b'm')),
        Key::N => Some(i32::from(b'n')),
        Key::O => Some(i32::from(b'o')),
        Key::P => Some(i32::from(b'p')),
        Key::Q => Some(i32::from(b'q')),
        Key::R => Some(i32::from(b'r')),
        Key::S => Some(i32::from(b's')),
        Key::T => Some(i32::from(b't')),
        Key::U => Some(i32::from(b'u')),
        Key::V => Some(i32::from(b'v')),
        Key::W => Some(i32::from(b'w')),
        Key::X => Some(i32::from(b'x')),
        Key::Y => Some(i32::from(b'y')),
        Key::Z => Some(i32::from(b'z')),
        Key::Left => Some(KEY_LEFT),
        Key::Up => Some(KEY_UP),
        Key::Right => Some(KEY_RIGHT),
        Key::Down => Some(KEY_DOWN),
        Key::Equal | Key::NumPadPlus => Some(i32::from(b'+')),
        Key::Minus | Key::NumPadMinus => Some(i32::from(b'-')),
        _ => None,
    }
}

#[inline]
fn pack_bgr(b: u8, g: u8, r: u8) -> u32 {
    (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
}

#[inline]
fn pack_gray(gray: u8) -> u32 {
    let v = u32::from(gray);
    (v << 16) | (v << 8) | v
}

/// Converts a validated `U8` 1/3/4-channel [`Mat`] (packed or strided) into a `minifb`
/// `0RGB` (`u32`) framebuffer, reusing `buffer`'s heap capacity when possible.
fn fill_u32_buffer(mat: &Mat, layout: &DisplayLayout, buffer: &mut Vec<u32>) {
    if buffer.len() != layout.pixel_count {
        buffer.resize(layout.pixel_count, 0);
    }

    let is_packed = mat.step == layout.packed_row;

    match mat.channels {
        1 => {
            if is_packed {
                for (&gray, dst_pixel) in mat.data[..layout.min_bytes].iter().zip(buffer.iter_mut())
                {
                    *dst_pixel = pack_gray(gray);
                }
            } else {
                for (row_idx, dst_row) in buffer.chunks_exact_mut(layout.width).enumerate() {
                    let start = row_idx * mat.step;
                    let src_row = &mat.data[start..start + layout.packed_row];
                    for (&gray, dst_pixel) in src_row.iter().zip(dst_row.iter_mut()) {
                        *dst_pixel = pack_gray(gray);
                    }
                }
            }
        }
        3 => {
            if is_packed {
                let (chunks, _) = mat.data[..layout.min_bytes].as_chunks::<3>();
                for (&[b, g, r], dst_pixel) in chunks.iter().zip(buffer.iter_mut()) {
                    *dst_pixel = pack_bgr(b, g, r);
                }
            } else {
                for (row_idx, dst_row) in buffer.chunks_exact_mut(layout.width).enumerate() {
                    let start = row_idx * mat.step;
                    let (chunks, _) = mat.data[start..start + layout.packed_row].as_chunks::<3>();
                    for (&[b, g, r], dst_pixel) in chunks.iter().zip(dst_row.iter_mut()) {
                        *dst_pixel = pack_bgr(b, g, r);
                    }
                }
            }
        }
        4 => {
            if is_packed {
                let (chunks, _) = mat.data[..layout.min_bytes].as_chunks::<4>();
                for (&[b, g, r, _a], dst_pixel) in chunks.iter().zip(buffer.iter_mut()) {
                    *dst_pixel = pack_bgr(b, g, r);
                }
            } else {
                for (row_idx, dst_row) in buffer.chunks_exact_mut(layout.width).enumerate() {
                    let start = row_idx * mat.step;
                    let (chunks, _) = mat.data[start..start + layout.packed_row].as_chunks::<4>();
                    for (&[b, g, r, _a], dst_pixel) in chunks.iter().zip(dst_row.iter_mut()) {
                        *dst_pixel = pack_bgr(b, g, r);
                    }
                }
            }
        }
        _ => unreachable!("channels already validated to be 1, 3, or 4"),
    }
}

#[cfg(test)]
pub(crate) fn mat_to_u32_buffer(mat: &Mat) -> Result<Vec<u32>> {
    let layout = validate_display_mat(mat)?;
    let mut buffer = Vec::with_capacity(layout.pixel_count);
    fill_u32_buffer(mat, &layout, &mut buffer);
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_1ch_grayscale_packed_and_strided() {
        let packed =
            Mat::from_raw_parts(vec![0x00, 0x7F, 0xAB, 0xFF], 2, 2, 2, 1, ElementType::U8).unwrap();
        assert_eq!(
            mat_to_u32_buffer(&packed).unwrap(),
            vec![0x0000_0000, 0x007F_7F7F, 0x00AB_ABAB, 0x00FF_FFFF]
        );

        // 2x2 grayscale with 2 bytes of trailing stride padding per row (step = 4)
        let strided = Mat::from_raw_parts(
            vec![
                0x10, 0x20, 0xDE, 0xAD, // row 0 + pad
                0x30, 0x40, 0xBE, 0xEF, // row 1 + pad
            ],
            2,
            2,
            4,
            1,
            ElementType::U8,
        )
        .unwrap();
        assert_eq!(
            mat_to_u32_buffer(&strided).unwrap(),
            vec![0x0010_1010, 0x0020_2020, 0x0030_3030, 0x0040_4040]
        );
    }

    #[test]
    fn converts_3ch_bgr_packed_and_strided() {
        let packed = Mat::from_raw_parts(
            vec![
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, // row 0
                0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, // row 1
            ],
            2,
            2,
            6,
            3,
            ElementType::U8,
        )
        .unwrap();
        assert_eq!(
            mat_to_u32_buffer(&packed).unwrap(),
            vec![0x0033_2211, 0x0066_5544, 0x0099_8877, 0x00CC_BBAA]
        );

        // 2x2 BGR24 with 2 bytes of padding per row (step = 8), omitting trailing pad on last row
        let strided = Mat::from_raw_parts(
            vec![
                0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0xFF, 0xFF, // row 0 + pad
                0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, // row 1 (exact min_bytes)
            ],
            2,
            2,
            8,
            3,
            ElementType::U8,
        )
        .unwrap();
        assert_eq!(
            mat_to_u32_buffer(&strided).unwrap(),
            vec![0x0003_0201, 0x0006_0504, 0x0009_0807, 0x000C_0B0A]
        );
    }

    #[test]
    fn converts_4ch_bgra_packed_and_strided() {
        let packed = Mat::from_raw_parts(
            vec![
                0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0x80, // row 0
                0x77, 0x88, 0x99, 0x00, 0xAA, 0xBB, 0xCC, 0x42, // row 1
            ],
            2,
            2,
            8,
            4,
            ElementType::U8,
        )
        .unwrap();
        assert_eq!(
            mat_to_u32_buffer(&packed).unwrap(),
            vec![0x0033_2211, 0x0066_5544, 0x0099_8877, 0x00CC_BBAA]
        );

        // 2x2 BGRA32 with 4 bytes of padding per row (step = 12)
        let strided = Mat::from_raw_parts(
            vec![
                0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0x7F, 0xAA, 0xBB, 0xCC, 0xDD, 0x70, 0x80,
                0x90, 0x01, 0xA0, 0xB0, 0xC0, 0x00, 0xEE, 0xEE, 0xEE, 0xEE,
            ],
            2,
            2,
            12,
            4,
            ElementType::U8,
        )
        .unwrap();
        assert_eq!(
            mat_to_u32_buffer(&strided).unwrap(),
            vec![0x0030_2010, 0x0060_5040, 0x0090_8070, 0x00C0_B0A0]
        );
    }

    #[test]
    fn rejects_empty_and_malformed_mats() {
        let empty = Mat::empty();
        assert!(matches!(
            mat_to_u32_buffer(&empty),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            imshow("should-not-open", &empty),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let mut bad_channels = Mat::try_new(2, 2, 3).unwrap();
        bad_channels.channels = 2;
        assert!(matches!(
            mat_to_u32_buffer(&bad_channels),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));

        let mut bad_stride = Mat::try_new(2, 2, 3).unwrap();
        bad_stride.step = 4;
        assert!(matches!(
            mat_to_u32_buffer(&bad_stride),
            Err(RustCvError::InvalidDimensions(_))
        ));

        let mut short_buf = Mat::try_new(2, 2, 3).unwrap();
        short_buf.data.truncate(6);
        assert!(matches!(
            mat_to_u32_buffer(&short_buf),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }

    #[test]
    fn rejects_u16_and_f32_mats() {
        let u16_mat = Mat::try_new_with_type(2, 2, 1, ElementType::U16).unwrap();
        assert!(matches!(
            mat_to_u32_buffer(&u16_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            imshow("should-not-open-u16", &u16_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let f32_mat = Mat::try_new_with_type(2, 2, 3, ElementType::F32).unwrap();
        assert!(matches!(
            mat_to_u32_buffer(&f32_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            imshow("should-not-open-f32", &f32_mat),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn fill_u32_buffer_reuses_existing_allocation() {
        let mat1 =
            Mat::from_raw_parts(vec![1, 2, 3, 4, 5, 6], 1, 2, 6, 3, ElementType::U8).unwrap();
        let mat2 =
            Mat::from_raw_parts(vec![7, 8, 9, 10, 11, 12], 1, 2, 6, 3, ElementType::U8).unwrap();

        let layout1 = validate_display_mat(&mat1).unwrap();
        let layout2 = validate_display_mat(&mat2).unwrap();
        let mut buffer = Vec::new();
        fill_u32_buffer(&mat1, &layout1, &mut buffer);
        let ptr = buffer.as_ptr();

        fill_u32_buffer(&mat2, &layout2, &mut buffer);
        assert_eq!(buffer.as_ptr(), ptr);
        assert_eq!(buffer, vec![0x0009_0807, 0x000C_0B0A]);
    }

    #[test]
    fn key_mapping_covers_control_digits_letters_arrows_and_signs() {
        assert_eq!(map_key_to_code(Key::Escape), Some(27));
        assert_eq!(map_key_to_code(Key::Space), Some(32));
        assert_eq!(map_key_to_code(Key::Enter), Some(13));
        assert_eq!(map_key_to_code(Key::NumPadEnter), Some(13));
        assert_eq!(map_key_to_code(Key::Tab), Some(9));
        assert_eq!(map_key_to_code(Key::Backspace), Some(8));

        assert_eq!(map_key_to_code(Key::Key0), Some(i32::from(b'0')));
        assert_eq!(map_key_to_code(Key::Key9), Some(i32::from(b'9')));
        assert_eq!(map_key_to_code(Key::NumPad5), Some(i32::from(b'5')));

        assert_eq!(map_key_to_code(Key::A), Some(i32::from(b'a')));
        assert_eq!(map_key_to_code(Key::Q), Some(113));
        assert_eq!(map_key_to_code(Key::Z), Some(i32::from(b'z')));

        assert_eq!(map_key_to_code(Key::Left), Some(KEY_LEFT));
        assert_eq!(map_key_to_code(Key::Up), Some(KEY_UP));
        assert_eq!(map_key_to_code(Key::Right), Some(KEY_RIGHT));
        assert_eq!(map_key_to_code(Key::Down), Some(KEY_DOWN));

        assert_eq!(map_key_to_code(Key::Equal), Some(i32::from(b'+')));
        assert_eq!(map_key_to_code(Key::NumPadPlus), Some(i32::from(b'+')));
        assert_eq!(map_key_to_code(Key::Minus), Some(i32::from(b'-')));
        assert_eq!(map_key_to_code(Key::NumPadMinus), Some(i32::from(b'-')));

        assert_eq!(map_key_to_code(Key::F1), None);
        assert_eq!(map_key_to_code(Key::LeftShift), None);
        assert_eq!(map_key_to_code(Key::Unknown), None);
    }

    #[test]
    fn headless_window_queries_when_no_windows_open() {
        assert!(!is_window_open("nonexistent-window").unwrap());
        destroy_window("nonexistent-window").unwrap();
        destroy_all_windows().unwrap();
        assert_eq!(wait_key(1).unwrap(), -1);
        assert_eq!(wait_key(25).unwrap(), -1);
    }
}
