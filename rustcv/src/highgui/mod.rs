use crate::core::mat::Mat;
use anyhow::{anyhow, Result};
use minifb::{Key, Window, WindowOptions}; // 去掉了 KeyRepeat，根据版本可能不需要
use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

// --- 关键修正：线程安全包装器 ---
// minifb::Window 在 Linux 上包含 X11 裸指针，默认不是 Send 的。
// 我们需要包装一下，并承诺它是 Send 的，以便存入全局 Mutex。
// 同时复用 Vec<u32> 渲染缓冲，避免每帧分配 ~1.2MB 内存。
struct SendWindow {
    window: Window,
    buffer: Vec<u32>,
}

// ⚠️ UNSAFE: 强制标记为 Send。
// 前提：我们在主线程中使用 imshow，且 Mutex 保证了同一时间只有一个线程访问。
unsafe impl Send for SendWindow {}

// --- 全局窗口管理器 ---
static WINDOW_MANAGER: Lazy<Mutex<HashMap<String, SendWindow>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

/// 在指定窗口中显示图像
pub fn imshow(winname: &str, mat: &Mat) -> Result<()> {
    let width = mat.cols as usize;
    let height = mat.rows as usize;

    // 1. 获取全局锁
    let mut manager = WINDOW_MANAGER
        .lock()
        .map_err(|_| anyhow!("Failed to lock window manager"))?;

    // 2. 检查是否需要重建窗口
    let need_recreate = if let Some(entry) = manager.get(winname) {
        let (win_w, win_h) = entry.window.get_size();
        win_w != width || win_h != height
    } else {
        true
    };

    if need_recreate {
        if manager.contains_key(winname) {
            manager.remove(winname);
        }

        let mut window = Window::new(
            winname,
            width,
            height,
            WindowOptions {
                resize: true,
                ..WindowOptions::default()
            },
        )
        .map_err(|e| anyhow!("Failed to create window: {}", e))?;

        // 禁用 minifb 内置 60Hz 节流，避免与摄像头帧同步产生双重等待掉帧
        window.limit_update_rate(None);

        let mut buffer = vec![0u32; width * height];
        fill_u32_buffer(mat, &mut buffer);

        window
            .update_with_buffer(&buffer, width, height)
            .map_err(|e| anyhow!("Initial update failed: {}", e))?;

        manager.insert(winname.to_string(), SendWindow { window, buffer });
    } else if let Some(entry) = manager.get_mut(winname) {
        fill_u32_buffer(mat, &mut entry.buffer);
        entry
            .window
            .update_with_buffer(&entry.buffer, width, height)
            .map_err(|e| anyhow!("Window update failed: {}", e))?;
    }

    Ok(())
}

/// 等待按键
pub fn wait_key(delay: i32) -> Result<i32> {
    let mut manager = WINDOW_MANAGER
        .lock()
        .map_err(|_| anyhow!("Failed to lock window manager"))?;

    // OpenCV 习惯传 wait_key(1) 仅用于轮询事件；在 macOS 上 sleep(1ms) 实际会因
    // 定时器合并阻塞 2-5ms 导致掉帧，因此 delay <= 1 时直接非阻塞轮询按键。
    if delay > 1 {
        std::thread::sleep(Duration::from_millis(delay as u64));
    }

    for entry in manager.values_mut() {
        let window = &mut entry.window;

        if window.is_key_down(Key::Escape) {
            return Ok(27);
        }
        if window.is_key_down(Key::Space) {
            return Ok(32);
        }
        if window.is_key_down(Key::Enter) {
            return Ok(13);
        }
        if window.is_key_down(Key::Q) {
            return Ok(113);
        }
    }

    Ok(-1)
}

/// 销毁所有窗口
pub fn destroy_all_windows() -> Result<()> {
    let mut manager = WINDOW_MANAGER
        .lock()
        .map_err(|_| anyhow!("Failed to lock manager"))?;
    manager.clear();
    Ok(())
}

// --- 内部辅助函数 (支持 Stride/Padding 与缓冲复用) ---
fn fill_u32_buffer(mat: &Mat, buffer: &mut Vec<u32>) {
    let width = mat.cols.max(0) as usize;
    let height = mat.rows.max(0) as usize;
    let pixel_count = width * height;
    if buffer.len() != pixel_count {
        buffer.resize(pixel_count, 0);
    }

    let packed_row = width * 3;
    if mat.step == packed_row {
        for (src_chunk, dst_pixel) in mat.data[..pixel_count * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(buffer.iter_mut())
        {
            let b = src_chunk[0] as u32;
            let g = src_chunk[1] as u32;
            let r = src_chunk[2] as u32;
            *dst_pixel = (r << 16) | (g << 8) | b;
        }
    } else {
        for r in 0..height {
            let row = mat.row_bytes(r as i32);
            let dst_row = &mut buffer[r * width..(r + 1) * width];
            for (src_chunk, dst_pixel) in row.as_chunks::<3>().0.iter().zip(dst_row.iter_mut()) {
                let b = src_chunk[0] as u32;
                let g = src_chunk[1] as u32;
                let r = src_chunk[2] as u32;
                *dst_pixel = (r << 16) | (g << 8) | b;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn mat_to_u32_buffer(mat: &Mat) -> Result<Vec<u32>> {
    let mut buffer = Vec::new();
    fill_u32_buffer(mat, &mut buffer);
    Ok(buffer)
}
