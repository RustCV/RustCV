//! OpenCV-compatible HighGUI window display and keyboard input backed by `minifb`.
//!
//! ## Pixel Packing & Framebuffer Reuse
//!
//! `minifb` expects a tightly packed row-major `Vec<u32>` framebuffer whose elements follow
//! the opaque `0x00RRGGBB` word layout (high byte zeroed, `R << 16`, `G << 8`, `B`).
//! [`imshow`] converts 1-channel grayscale (`U8`), 3-channel OpenCV `BGR24`, and 4-channel
//! `BGRA32` (alpha discarded) [`Mat`] buffers—both tightly packed and stride-padded—into a
//! per-window `Vec<u32>` that is reused across frames and even salvaged across resolution
//! changes to eliminate steady-state heap allocations.
//!
//! ## Event Loop, Frame Pacing & Input
//!
//! - **No double-throttling**: Newly created windows disable `minifb`'s default 60 Hz sleep
//!   limiter (`set_target_fps(0)`) so hardware camera pacing and [`wait_key`] delays never
//!   fight an unsynchronized software timer.
//! - **Single event pump per frame**: `imshow` records that `update_with_buffer` already
//!   pumped native OS events (`frame_presented`), so an immediately following `wait_key(1)`
//!   avoids issuing a redundant second `window.update()`.
//! - **Clean window-close handling**: Windows closed by the user (`!is_open()`) are pruned
//!   automatically during [`wait_key`]; when the last open window closes, [`wait_key`]
//!   returns [`KEY_ESCAPE`] (`27`) so standard OpenCV loops exit cleanly.
//! - **Edge-triggered keys**: Keyboard polling uses `KeyRepeat::No` so holding a key does
//!   not flood resolution hot-reload or capture-control handlers with duplicate events.
//!
//! # Main-Thread Safety
//! All windowing functions in this module ([`imshow`], [`wait_key`], [`is_window_open`],
//! [`destroy_window`], [`destroy_all_windows`]) **must be called from the main thread**.
//! Native windowing toolkits—most notably macOS AppKit / Cocoa—require window creation,
//! rendering, and event polling to execute on the process main thread and may abort or
//! leave windows unresponsive if called from background threads.
//!
//! Window handles are stored in thread-local storage (`RefCell<HashMap<...>>`) paired with
//! a process-wide [`std::sync::Mutex`] tracking the active GUI owner's [`std::thread::ThreadId`]
//! while windows are open (released automatically once all windows are closed). On macOS,
//! claiming ownership also verifies `pthread_main_np() != 0` so non-main threads are rejected
//! cleanly with [`RustCvError::Window`] without poisoning the process-wide owner slot.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::thread::ThreadId;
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

/// Wrapper pairing a `minifb::Window` with a reusable `0x00RRGGBB` (`u32`) framebuffer so hot
/// capture loops avoid per-frame multi-megabyte allocations.
struct ManagedWindow {
    /// Underlying native `minifb` window handle.
    window: Window,
    /// Persistent `buf_w * buf_h` `0x00RRGGBB` pixel buffer reused across frames and window recreations.
    buffer: Vec<u32>,
    /// Pixel width of the image buffer currently bound to this window.
    buf_w: usize,
    /// Pixel height of the image buffer currently bound to this window.
    buf_h: usize,
    /// Tracks whether `imshow` already presented a frame and pumped native OS events via
    /// `update_with_buffer` on the current loop iteration, allowing the immediately following
    /// `wait_key` call to skip a redundant `window.update()`.
    frame_presented: bool,
}

/// Tracks the thread that currently owns active HighGUI windows so cross-thread calls are
/// rejected deterministically while windows are open, and ownership is released once all
/// windows close so headless queries never permanently poison the process.
static GUI_OWNER: Mutex<Option<ThreadId>> = Mutex::new(None);

thread_local! {
    /// Thread-local registry mapping HighGUI window titles to their live `minifb` handles and
    /// reusable framebuffers. Because `minifb::Window` is `!Send`, storing it in thread-local
    /// storage eliminates `unsafe impl Send` and global mutex contention/poisoning.
    static WINDOWS: RefCell<HashMap<String, ManagedWindow>> = RefCell::new(HashMap::new());
}

/// Returns `true` if the current thread is permitted by the OS GUI toolkit to create windows.
#[cfg(target_os = "macos")]
fn is_os_main_thread() -> bool {
    extern "C" {
        fn pthread_main_np() -> std::os::raw::c_int;
    }
    // SAFETY: `pthread_main_np` is a thread-safe macOS libc function taking no arguments and
    // returning non-zero iff the caller is on the process main thread.
    unsafe { pthread_main_np() != 0 }
}

/// Returns `true` if the current thread is permitted by the OS GUI toolkit to create windows.
#[cfg(not(target_os = "macos"))]
fn is_os_main_thread() -> bool {
    true
}

/// RAII guard that releases `owner_slot` when the current thread exits [`with_windows_in`]
/// (including during panics/unwinds) if the thread-local window registry is empty and not
/// currently mutably borrowed by an outer re-entrant frame.
struct GuiOwnerReleaseGuard<'a> {
    owner_slot: &'a Mutex<Option<ThreadId>>,
    current: ThreadId,
}

impl Drop for GuiOwnerReleaseGuard<'_> {
    fn drop(&mut self) {
        let is_empty = WINDOWS
            .try_with(|cell| cell.try_borrow().map(|m| m.is_empty()).unwrap_or(false))
            .unwrap_or(false);
        if is_empty {
            let mut guard = self.owner_slot.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == Some(self.current) {
                *guard = None;
            }
        }
    }
}

/// Borrow the thread-local HighGUI window registry after checking/claiming `owner_slot`.
///
/// The `owner_slot` mutex is only locked briefly before and after accessing `WINDOWS`, never
/// across `f(&mut manager)` or `wait_key` sleeps, so cross-thread callers receive immediate
/// [`RustCvError::Window`] rejections instead of blocking.
fn with_windows_in<T, F>(
    owner_slot: &Mutex<Option<ThreadId>>,
    claim_owner: bool,
    on_main_thread: bool,
    f: F,
) -> Result<T>
where
    F: FnOnce(&mut HashMap<String, ManagedWindow>) -> Result<T>,
{
    let current = std::thread::current().id();
    {
        let mut guard = owner_slot.lock().unwrap_or_else(|e| e.into_inner());
        match *guard {
            Some(owner) if owner != current => {
                return Err(RustCvError::Window(
                    "HighGUI functions must all be called from the same GUI/main thread"
                        .to_string(),
                ));
            }
            Some(_) => {}
            None if claim_owner => {
                if !on_main_thread {
                    return Err(RustCvError::Window(
                        "HighGUI windows on macOS must be created and displayed on the main thread"
                            .to_string(),
                    ));
                }
                *guard = Some(current);
            }
            None => {}
        }
    }

    let _release_guard = GuiOwnerReleaseGuard {
        owner_slot,
        current,
    };

    WINDOWS.with(|cell| {
        let mut manager = cell.try_borrow_mut().map_err(|_| {
            RustCvError::Window("re-entrant HighGUI access is not permitted".to_string())
        })?;
        f(&mut manager)
    })
}

/// Borrow the thread-local HighGUI window registry while claiming GUI thread ownership if unowned.
fn with_windows_claim<T, F>(f: F) -> Result<T>
where
    F: FnOnce(&mut HashMap<String, ManagedWindow>) -> Result<T>,
{
    with_windows_in(&GUI_OWNER, true, is_os_main_thread(), f)
}

/// Borrow the thread-local HighGUI window registry for query/cleanup without claiming ownership.
fn with_windows_query<T, F>(f: F) -> Result<T>
where
    F: FnOnce(&mut HashMap<String, ManagedWindow>) -> Result<T>,
{
    with_windows_in(&GUI_OWNER, false, is_os_main_thread(), f)
}

/// Pre-validated geometric and byte-stride layout extracted from a displayable `U8` [`Mat`].
struct DisplayLayout {
    /// Active image width in pixels (`mat.cols`).
    width: usize,
    /// Active image height in pixels (`mat.rows`).
    height: usize,
    /// Total number of `u32` pixels in the packed `minifb` framebuffer (`width * height`).
    pixel_count: usize,
    /// Active (non-padded) source bytes per scanline (`width * mat.channels`).
    packed_row: usize,
    /// Minimum required backing byte length (`(height - 1) * mat.step + packed_row`).
    min_bytes: usize,
}

/// Validate that `mat` is a non-empty `U8` interleaved (`HWC`) 1/3/4-channel image with sound
/// stride and buffer bounds.
fn validate_display_mat(mat: &Mat) -> Result<DisplayLayout> {
    if mat.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "cannot display an empty Mat".to_string(),
        ));
    }
    mat.validate_hwc("highgui::imshow")?;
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
    let u32_bytes = pixel_count
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("framebuffer byte size overflow".to_string())
        })?;
    if u32_bytes > isize::MAX as usize {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "framebuffer size ({u32_bytes} bytes) exceeds address space limit"
        )));
    }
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

    // Only the active `packed_row` bytes are required on the final scanline (consistent with
    // `Mat::from_raw_parts`), so ROI views or strided buffers that omit trailing alignment
    // padding after the last row are accepted cleanly.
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
/// If an existing window named `winname` was closed by the user or the input `mat` resolution
/// changed compared to the previously bound framebuffer (`buf_w × buf_h`), its stale handle
/// is replaced while reusing the internal `u32` framebuffer allocation. Manual OS window
/// resizing (or tiling window manager layout changes) does **not** recreate the window.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa). Calling from
/// another thread after the GUI thread has been established returns [`RustCvError::Window`].
///
/// # Errors
/// Returns:
/// - [`RustCvError::InvalidDimensions`] if `mat` is empty, has invalid stride, or has a
///   truncated backing buffer.
/// - [`RustCvError::UnsupportedFormat`] if `mat.elem_type != ElementType::U8`.
/// - [`RustCvError::UnsupportedChannels`] if `mat.channels` is not `1`, `3`, or `4`.
/// - [`RustCvError::Window`] if called from a non-GUI thread or if creating/updating the
///   native window fails.
pub fn imshow(winname: &str, mat: &Mat) -> Result<()> {
    let layout = validate_display_mat(mat)?;
    let width = layout.width;
    let height = layout.height;

    with_windows_claim(|manager| {
        // Compare against the last submitted framebuffer dimensions (`buf_w × buf_h`), NOT
        // `entry.window.get_size()`, so manual user window resizing or tiling window managers
        // (i3, sway, aerospace) never trigger a destroy/recreate flicker loop.
        let need_recreate = match manager.get(winname) {
            Some(entry) if entry.window.is_open() => entry.buf_w != width || entry.buf_h != height,
            _ => true,
        };

        if need_recreate {
            // Remove any closed or resolution-changed window before creating the replacement,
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
            .map_err(|e| {
                RustCvError::Window(format!("failed to create window '{winname}': {e}"))
            })?;

            // Disable `minifb`'s built-in 60 Hz frame limiter (~16.67 ms software sleep inside
            // `update()` / `update_with_buffer()`). Hardware cameras are already paced by their
            // own sensor exposure/VSYNC clock (30/60/90/120 fps); leaving the 60 Hz limiter
            // enabled causes beat-frequency phase drift against 60 fps cameras (periodic frame
            // drops and extra latency) and artificially caps >60 fps cameras or fast offline
            // playback. Setting `0` disables internal sleeping so capture hardware or
            // `wait_key(delay)` governs pacing.
            window.set_target_fps(0);

            fill_u32_buffer(mat, &layout, &mut buffer)?;

            window
                .update_with_buffer(&buffer, width, height)
                .map_err(|e| {
                    RustCvError::Window(format!(
                        "initial update failed for window '{winname}': {e}"
                    ))
                })?;

            // Mark `frame_presented = true`: `update_with_buffer` both presents the framebuffer
            // and pumps the OS event loop, so an immediately following `wait_key(1)` need not
            // call `window.update()` a second time for this frame.
            manager.insert(
                winname.to_string(),
                ManagedWindow {
                    window,
                    buffer,
                    buf_w: width,
                    buf_h: height,
                    frame_presented: true,
                },
            );
        } else if let Some(entry) = manager.get_mut(winname) {
            fill_u32_buffer(mat, &layout, &mut entry.buffer)?;
            entry
                .window
                .update_with_buffer(&entry.buffer, width, height)
                .map_err(|e| {
                    RustCvError::Window(format!("window update failed for '{winname}': {e}"))
                })?;
            // Record that OS events were already pumped by `update_with_buffer` for this iteration.
            entry.frame_presented = true;
        }

        Ok(())
    })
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
/// Returns [`RustCvError::Window`] if called from a thread other than the GUI thread.
pub fn is_window_open(winname: &str) -> Result<bool> {
    with_windows_query(|manager| match manager.get(winname) {
        Some(entry) if entry.window.is_open() => Ok(true),
        Some(_) => {
            manager.remove(winname);
            Ok(false)
        }
        None => Ok(false),
    })
}

/// Polls HighGUI window events and keyboard input, optionally waiting indefinitely or up to
/// `delay` ms.
///
/// # Delay Behavior
/// - `delay <= 0`: Matches OpenCV `waitKey(0)` semantics—blocks until a key is pressed or all
///   open windows are closed, pumping native events in short slices (10 ms). Returns `Ok(-1)`
///   immediately if no windows are currently open so headless callers and tests never hang.
/// - `delay == 1`: Performs an immediate, non-blocking poll without sleeping. OpenCV idioms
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
/// - Equals (`=`): ASCII `61` (`b'='`)
/// - NumPad Plus (`+`): ASCII `43` (`b'+'`)
/// - Minus (`-` and NumPad `-`): ASCII `45` (`b'-'`)
/// - No key pressed: `-1`
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if called from a thread other than the GUI thread.
pub fn wait_key(delay: i32) -> Result<i32> {
    with_windows_query(|manager| {
        // Perform an immediate poll first so pending keystrokes or window closes from the
        // preceding `imshow` frame are observed with zero sleep latency.
        match pump_and_poll(manager) {
            PollOutcome::Key(code) => return Ok(code),
            PollOutcome::AllWindowsClosed => return Ok(KEY_ESCAPE),
            PollOutcome::None => {}
        }

        // Return immediately when no windows are open (including for `delay <= 0`) so headless
        // callers and automated tests never block forever.
        if manager.is_empty() {
            return Ok(-1);
        }

        // Fast single-poll path for `delay == 1` (standard OpenCV `wait_key(1)` loops would
        // otherwise suffer 2–5 ms OS timer-coalescing oversleeps on macOS/Windows and drop frames).
        if delay == 1 {
            return Ok(-1);
        }

        const POLL_SLICE: Duration = Duration::from_millis(10);

        // OpenCV `waitKey(0)` semantics: wait indefinitely while at least one window remains open,
        // pumping OS events in 10 ms slices until a key is pressed or all windows close.
        if delay <= 0 {
            loop {
                std::thread::sleep(POLL_SLICE);

                match pump_and_poll(manager) {
                    PollOutcome::Key(code) => return Ok(code),
                    PollOutcome::AllWindowsClosed => return Ok(KEY_ESCAPE),
                    PollOutcome::None => {
                        if manager.is_empty() {
                            return Ok(-1);
                        }
                    }
                }
            }
        }

        // For `delay > 1`, slice the wait into <=10 ms increments rather than sleeping the full
        // duration at once so the OS event loop stays responsive (preventing unresponsive-window
        // dialogs) and keystrokes or title-bar close clicks are detected within ~10 ms.
        let deadline = Instant::now() + Duration::from_millis(delay as u64);

        while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining.min(POLL_SLICE));

            match pump_and_poll(manager) {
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
    })
}

/// Destroys a single named HighGUI window.
///
/// Succeeds as a no-op if `winname` does not exist or has already been closed.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if called from a thread other than the GUI thread.
pub fn destroy_window(winname: &str) -> Result<()> {
    with_windows_query(|manager| {
        manager.remove(winname);
        Ok(())
    })
}

/// Destroys all currently managed HighGUI windows.
///
/// # Main-Thread Safety
/// Must be called on the main thread (strictly required on macOS AppKit / Cocoa).
///
/// # Errors
/// Returns [`RustCvError::Window`] if called from a thread other than the GUI thread.
pub fn destroy_all_windows() -> Result<()> {
    with_windows_query(|manager| {
        manager.clear();
        Ok(())
    })
}

/// Outcome of a single [`pump_and_poll`] iteration across all managed windows.
enum PollOutcome {
    /// A mapped key press was detected.
    Key(i32),
    /// One or more windows closed during this poll and zero open windows remain.
    AllWindowsClosed,
    /// No key press and no all-windows-closed transition occurred.
    None,
}

/// Pump native OS events for windows that have not already presented a frame on this iteration,
/// prune closed windows, and inspect edge-triggered keyboard input.
fn pump_and_poll(manager: &mut HashMap<String, ManagedWindow>) -> PollOutcome {
    // Deduplicate `window.update()` inside `imshow(...)` + `wait_key(1)` loops:
    // `imshow` calls `window.update_with_buffer(...)`, which already uploads pixels *and* pumps
    // the OS event queue, setting `frame_presented = true`. Consuming that flag here skips a
    // redundant second `window.update()` on the same frame (avoiding doubled Cocoa/Win32/X11
    // pump overhead, redundant redraws, and extra latency). Subsequent `POLL_SLICE` iterations
    // (for `delay > 1`) or standalone `wait_key` calls see `frame_presented == false` and pump
    // events normally via `window.update()`.
    for entry in manager.values_mut() {
        if entry.frame_presented {
            entry.frame_presented = false;
        } else if entry.window.is_open() {
            entry.window.update();
        }
    }

    // Handle window close events (`!is_open()`):
    // When the user clicks the native close button (or uses Cmd+W / Alt+F4), `minifb` flips
    // `window.is_open()` to `false`. `retain` immediately drops closed window handles and frees
    // their framebuffers. Comparing `before_len` distinguishes "the last open window just closed"
    // (`any_closed && manager.is_empty()` -> `AllWindowsClosed` -> `wait_key` returns `KEY_ESCAPE`)
    // from "no windows were open when `wait_key` was entered" (`!any_closed && manager.is_empty()`
    // -> `None` -> `-1`). In multi-window sessions where other windows remain open, only the
    // closed window is pruned and polling continues for the surviving windows.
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

/// Scan all currently open windows for newly pressed keys using strictly edge-triggered input.
fn poll_pressed_key(manager: &HashMap<String, ManagedWindow>) -> Option<i32> {
    let mut first_key: Option<i32> = None;
    for entry in manager.values() {
        // Use `KeyRepeat::No` (edge-triggered down transitions only) rather than `KeyRepeat::Yes`:
        // OS auto-repeat ticks fire continuously while a key is held or while a blocking hardware
        // operation (such as camera resolution hot-reload + window recreation on Space) is in
        // flight, which would flood the queue with duplicate presses and trigger cascading camera
        // restarts. `Key::Escape` short-circuits immediately so exit requests take priority
        // regardless of `HashMap` iteration order across multiple windows.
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

/// Translate a `minifb::Key` into an OpenCV-compatible key code (lowercase ASCII for letters,
/// ASCII for digits/punctuation/controls, GTK/X11 `81`–`84` for arrows, `None` if unmapped).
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
        Key::Equal => Some(i32::from(b'=')),
        Key::NumPadPlus => Some(i32::from(b'+')),
        Key::Minus | Key::NumPadMinus => Some(i32::from(b'-')),
        _ => None,
    }
}

/// Pack an OpenCV `[B, G, R]` pixel into `minifb`'s opaque `0x00RRGGBB` `u32` pixel format
/// (bits `31..24` = `0x00`, `23..16` = Red, `15..8` = Green, `7..0` = Blue).
#[inline]
fn pack_bgr(b: u8, g: u8, r: u8) -> u32 {
    (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
}

/// Replicate an 8-bit grayscale luminance byte `Y` across all three RGB channels (`0x00YYYYYY`)
/// to render neutral gray in `minifb`'s `0x00RRGGBB` framebuffer.
#[inline]
fn pack_gray(gray: u8) -> u32 {
    let v = u32::from(gray);
    (v << 16) | (v << 8) | v
}

/// Converts a validated `U8` 1/3/4-channel [`Mat`] (packed or strided) into a tightly packed
/// `minifb` `0x00RRGGBB` (`u32`) framebuffer, reusing `buffer`'s heap capacity when possible.
///
/// # Mapping Rules
/// - **1-channel grayscale (`U8`)**: Replicates each byte `Y` into `0x00YYYYYY`.
/// - **3-channel `BGR24`**: Reorders `[B, G, R]` into `(R << 16) | (G << 8) | B` (`0x00RRGGBB`).
/// - **4-channel `BGRA32`**: Reorders `[B, G, R, _a]` into `0x00RRGGBB` and discards alpha,
///   because `minifb`'s `0RGB` framebuffer is opaque and ignores bits `31..24`.
/// - **Packed vs. strided**: When `mat.step == layout.packed_row`, the entire frame is read as
///   one contiguous slice (`mat.data[..layout.min_bytes]`) using `as_chunks::<N>()` to eliminate
///   per-row slicing and per-pixel bounds checks (aiding LLVM auto-vectorization). When
///   `mat.step > layout.packed_row`, each scanline is sliced to `start..start + layout.packed_row`
///   at row offset `row_idx * mat.step`, cleanly skipping trailing row alignment padding.
fn fill_u32_buffer(mat: &Mat, layout: &DisplayLayout, buffer: &mut Vec<u32>) -> Result<()> {
    // Only reserve/resize when dimensions change so steady-state frames perform zero heap allocations.
    if layout.pixel_count > buffer.capacity() {
        let additional = layout.pixel_count - buffer.len();
        buffer.try_reserve_exact(additional).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to allocate {} u32 framebuffer pixels",
                layout.pixel_count
            ))
        })?;
    }
    if buffer.len() != layout.pixel_count {
        buffer.resize(layout.pixel_count, 0);
    }

    let is_packed = mat.step == layout.packed_row;

    match mat.channels {
        1 => {
            if is_packed {
                // Fast path: contiguous grayscale raster mapped directly into `0x00YYYYYY`.
                for (&gray, dst_pixel) in mat.data[..layout.min_bytes].iter().zip(buffer.iter_mut())
                {
                    *dst_pixel = pack_gray(gray);
                }
            } else {
                // Strided path: skip `mat.step - layout.packed_row` padding bytes at each row end.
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
                // Fast path: fixed 3-byte `[B, G, R]` chunks across the contiguous frame.
                let (chunks, _) = mat.data[..layout.min_bytes].as_chunks::<3>();
                for (&[b, g, r], dst_pixel) in chunks.iter().zip(buffer.iter_mut()) {
                    *dst_pixel = pack_bgr(b, g, r);
                }
            } else {
                // Strided path: slice active `width * 3` bytes per row, skipping alignment padding.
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
                // Fast path: fixed 4-byte `[B, G, R, _a]` chunks; alpha is dropped for opaque `0RGB`.
                let (chunks, _) = mat.data[..layout.min_bytes].as_chunks::<4>();
                for (&[b, g, r, _a], dst_pixel) in chunks.iter().zip(buffer.iter_mut()) {
                    *dst_pixel = pack_bgr(b, g, r);
                }
            } else {
                // Strided path: slice active `width * 4` bytes per row, dropping alpha and padding.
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
    Ok(())
}

/// Headless test helper that validates `mat` and converts it into a fresh `0x00RRGGBB` buffer
/// without opening a native window.
#[cfg(test)]
pub(crate) fn mat_to_u32_buffer(mat: &Mat) -> Result<Vec<u32>> {
    let layout = validate_display_mat(mat)?;
    let mut buffer = Vec::new();
    fill_u32_buffer(mat, &layout, &mut buffer)?;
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
        fill_u32_buffer(&mat1, &layout1, &mut buffer).unwrap();
        let ptr = buffer.as_ptr();

        fill_u32_buffer(&mat2, &layout2, &mut buffer).unwrap();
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

        assert_eq!(map_key_to_code(Key::Equal), Some(i32::from(b'=')));
        assert_eq!(map_key_to_code(Key::NumPadPlus), Some(i32::from(b'+')));
        assert_eq!(map_key_to_code(Key::Minus), Some(i32::from(b'-')));
        assert_eq!(map_key_to_code(Key::NumPadMinus), Some(i32::from(b'-')));

        assert_eq!(map_key_to_code(Key::F1), None);
        assert_eq!(map_key_to_code(Key::LeftShift), None);
        assert_eq!(map_key_to_code(Key::Unknown), None);
    }

    #[test]
    fn gui_owner_releases_on_empty_and_rejects_macos_non_main_thread() {
        use std::sync::{Arc, Barrier, Mutex};

        let slot: Arc<Mutex<Option<ThreadId>>> = Arc::new(Mutex::new(None));

        // (a) Read-only/cleanup query (`claim_owner = false`) on thread B leaves `slot` unowned.
        let slot_b = Arc::clone(&slot);
        std::thread::spawn(move || {
            let res = with_windows_in(&slot_b, false, true, |_| Ok(42));
            assert_eq!(res.unwrap(), 42);
            assert!(slot_b.lock().unwrap().is_none());
        })
        .join()
        .expect("thread B headless query should not panic");
        assert!(slot.lock().unwrap().is_none());

        // (b) `claim_owner = true, on_main_thread = false` rejects cleanly without poisoning `slot`.
        let slot_non_main = Arc::clone(&slot);
        std::thread::spawn(move || {
            let res = with_windows_in(&slot_non_main, true, false, |_| Ok(()));
            assert!(matches!(res, Err(RustCvError::Window(_))));
            assert!(slot_non_main.lock().unwrap().is_none());
        })
        .join()
        .expect("non-main thread rejection should not panic");
        assert!(slot.lock().unwrap().is_none());

        // (c) While thread A holds active GUI ownership inside `with_windows_in`, thread B is
        // rejected immediately (`claim_owner = false` and `true`) without blocking on `slot`.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let slot_a = Arc::clone(&slot);
        let entered_a = Arc::clone(&entered);
        let release_a = Arc::clone(&release);
        let handle_a = std::thread::spawn(move || {
            let tid_a = std::thread::current().id();
            with_windows_in(&slot_a, true, true, |_| {
                assert_eq!(*slot_a.lock().unwrap(), Some(tid_a));
                entered_a.wait();
                release_a.wait();
                Ok(())
            })
            .expect("thread A should own GUI slot cleanly");
            // (d) Returning with an empty window map releases `slot` back to `None`.
            assert!(slot_a.lock().unwrap().is_none());
        });

        entered.wait();
        let slot_b2 = Arc::clone(&slot);
        let res_query = with_windows_in(&slot_b2, false, true, |_| Ok(()));
        assert!(matches!(res_query, Err(RustCvError::Window(_))));
        let res_claim = with_windows_in(&slot_b2, true, true, |_| Ok(()));
        assert!(matches!(res_claim, Err(RustCvError::Window(_))));
        release.wait();

        handle_a.join().expect("thread A should not panic");
        assert!(slot.lock().unwrap().is_none());

        // (d) After thread A releases `slot`, another thread can claim ownership cleanly.
        let slot_c = Arc::clone(&slot);
        std::thread::spawn(move || {
            let tid_c = std::thread::current().id();
            with_windows_in(&slot_c, true, true, |_| {
                assert_eq!(*slot_c.lock().unwrap(), Some(tid_c));
                Ok(())
            })
            .expect("thread C should claim released GUI slot cleanly");
            assert!(slot_c.lock().unwrap().is_none());
        })
        .join()
        .expect("thread C should not panic");
    }

    #[test]
    fn with_windows_in_releases_owner_on_panic_when_empty() {
        let slot = std::sync::Mutex::new(None);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = with_windows_in(&slot, true, true, |_| -> Result<()> {
                panic!("boom");
            });
        }));
        assert!(panicked.is_err());
        assert!(
            slot.lock().unwrap().is_none(),
            "owner slot must be released on panic unwind when WINDOWS is empty"
        );

        std::thread::scope(|s| {
            let bg = s
                .spawn(|| with_windows_in(&slot, true, true, |_| Ok(())))
                .join()
                .expect("second thread should not panic");
            assert!(
                bg.is_ok(),
                "second thread must acquire slot cleanly after panic unwind: {bg:?}"
            );
        });
        assert!(slot.lock().unwrap().is_none());

        // Re-entrancy protection: a nested `with_windows_in` that fails with `try_borrow_mut`
        // error must NOT clear `slot` prematurely while the outer `with_windows_in` still owns it.
        let slot2 = std::sync::Mutex::new(None);
        let outer_tid = std::thread::current().id();
        with_windows_in(&slot2, true, true, |_| {
            assert_eq!(*slot2.lock().unwrap(), Some(outer_tid));
            let reentrant = with_windows_in(&slot2, false, true, |_| Ok(()));
            assert!(matches!(reentrant, Err(RustCvError::Window(_))));
            assert_eq!(
                *slot2.lock().unwrap(),
                Some(outer_tid),
                "nested re-entrant Err must preserve outer ownership until outer call returns"
            );
            Ok(())
        })
        .expect("outer with_windows_in should succeed");
        assert!(slot2.lock().unwrap().is_none());
    }

    #[test]
    fn ensure_gui_thread_rejects_other_threads() {
        let slot = std::sync::Mutex::new(None);
        with_windows_in(&slot, true, true, |_| {
            std::thread::scope(|s| {
                let bg_result = s
                    .spawn(|| with_windows_in(&slot, true, true, |_| Ok(())))
                    .join()
                    .expect("background thread should not panic");
                assert!(matches!(bg_result, Err(RustCvError::Window(_))));
            });
            Ok(())
        })
        .expect("initial thread claims GUI slot");
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn headless_window_queries_and_cross_thread_rejection() {
        assert!(!is_window_open("nonexistent-window").unwrap());
        destroy_window("nonexistent-window").unwrap();
        destroy_all_windows().unwrap();
        // Headless `wait_key(0)` and negative delays must return `-1` immediately without hanging.
        assert_eq!(wait_key(0).unwrap(), -1);
        assert_eq!(wait_key(-10).unwrap(), -1);
        assert_eq!(wait_key(1).unwrap(), -1);
        assert_eq!(wait_key(25).unwrap(), -1);

        // Headless queries on one thread must NOT lock out subsequent threads.
        let bg_checks = std::thread::spawn(|| {
            assert_eq!(wait_key(0).unwrap(), -1);
            assert!(!is_window_open("cross-thread").unwrap());
            destroy_window("cross-thread").unwrap();
            destroy_all_windows().unwrap();

            #[cfg(target_os = "macos")]
            {
                let valid = Mat::try_new(1, 1, 3).unwrap();
                assert!(matches!(
                    imshow("cross-thread", &valid),
                    Err(RustCvError::Window(_))
                ));
            }
        })
        .join();
        assert!(bg_checks.is_ok());
    }

    #[test]
    fn validate_display_mat_rejects_chw_matrices() {
        use crate::core::mat::TensorLayout;

        for channels in [1u8, 3u8, 4u8] {
            let chw = Mat::try_new_with_layout(4, 8, channels, ElementType::U8, TensorLayout::Chw)
                .unwrap();
            assert!(
                matches!(
                    validate_display_mat(&chw),
                    Err(RustCvError::UnsupportedFormat(_))
                ),
                "expected UnsupportedFormat for {channels}ch CHW Mat"
            );
        }

        // Even when CHW row stride happens to be >= cols * channels due to 64-byte alignment
        // (e.g., cols=4, channels=3, step=64 >= 12), CHW must still be rejected.
        let aligned_chw =
            Mat::try_new_aligned(4, 4, 3, ElementType::U8, TensorLayout::Chw, 64).unwrap();
        assert!(aligned_chw.step >= (aligned_chw.cols as usize) * 3);
        assert!(matches!(
            validate_display_mat(&aligned_chw),
            Err(RustCvError::UnsupportedFormat(_))
        ));
    }
}
