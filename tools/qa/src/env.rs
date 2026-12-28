//! Host environment fingerprinting and privacy sanitization for public QA reports.

use std::env;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Sanitized host environment metadata embedded at the top of every report.
#[derive(Debug, Clone)]
pub struct EnvInfo {
    pub os_pretty: String,
    pub arch: String,
    pub cpu: String,
    pub simd_backend: String,
    pub logical_cpus: usize,
    pub rustc_version: String,
    pub git_commit: String,
    pub git_dirty: bool,
    pub release_version: String,
    pub timestamp_utc: String,
    pub platform_slug: String,
}

/// Collect host environment information without exposing private usernames or hostnames.
pub fn collect_env(repo_root: &Path, release_version: &str) -> EnvInfo {
    let os_id = env::consts::OS.to_string();
    let arch = env::consts::ARCH.to_string();
    let platform_slug = format!("{os_id}-{arch}");

    let os_pretty = detect_os_pretty();
    let cpu = detect_cpu();
    let simd_backend = rustcv::simd_backend().to_string();
    let logical_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let rustc_version = run_trim("rustc", &["--version"]).unwrap_or_else(|| "unknown".to_string());
    let git_commit = run_trim_in(repo_root, "git", &["rev-parse", "--short", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    let git_dirty = run_trim_in(repo_root, "git", &["status", "--porcelain"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let timestamp_utc = utc_timestamp_iso8601();

    EnvInfo {
        os_pretty,
        arch,
        cpu,
        simd_backend,
        logical_cpus,
        rustc_version,
        git_commit,
        git_dirty,
        release_version: release_version.to_string(),
        timestamp_utc,
        platform_slug,
    }
}

/// Redact local home directory, workspace root, and OS username so reports are safe to publish.
pub fn sanitize_text(input: &str, repo_root: &Path) -> String {
    let mut out = input.to_string();

    if let Some(root_str) = repo_root.to_str() {
        if !root_str.is_empty() {
            out = out.replace(root_str, "<WORKSPACE>");
        }
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Ok(home) = env::var(var) {
            if home.len() > 3 {
                out = out.replace(&home, "<HOME>");
            }
        }
    }
    for var in ["USER", "USERNAME"] {
        if let Ok(user) = env::var(var) {
            if user.len() >= 3 {
                let slash_pattern = format!("/{user}/");
                out = out.replace(&slash_pattern, "/<USER>/");
                let backslash_pattern = format!("\\{user}\\");
                out = out.replace(&backslash_pattern, "\\<USER>\\");
            }
        }
    }

    out
}

fn detect_os_pretty() -> String {
    #[cfg(target_os = "macos")]
    {
        let name = run_trim("sw_vers", &["-productName"]).unwrap_or_else(|| "macOS".to_string());
        let ver = run_trim("sw_vers", &["-productVersion"]).unwrap_or_default();
        let build = run_trim("sw_vers", &["-buildVersion"]).unwrap_or_default();
        let kernel = run_trim("uname", &["-r"]).unwrap_or_default();
        format!("{name} {ver} ({build}, Darwin {kernel})")
    }
    #[cfg(target_os = "linux")]
    {
        let distro = std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|content| {
                content
                    .lines()
                    .find(|l| l.starts_with("PRETTY_NAME="))
                    .map(|l| l.trim_start_matches("PRETTY_NAME=").trim_matches('"').to_string())
            })
            .unwrap_or_else(|| "Linux".to_string());
        let kernel = run_trim("uname", &["-r"]).unwrap_or_default();
        format!("{distro} (kernel {kernel})")
    }
    #[cfg(target_os = "windows")]
    {
        let ver = run_trim("cmd", &["/C", "ver"]).unwrap_or_else(|| "Windows".to_string());
        ver
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        env::consts::OS.to_string()
    }
}

fn detect_cpu() -> String {
    #[cfg(target_os = "macos")]
    {
        run_trim("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| env::consts::ARCH.to_string())
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|content| {
                content
                    .lines()
                    .find(|l| l.starts_with("model name") || l.starts_with("Model"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|s| s.trim().to_string())
            })
            .unwrap_or_else(|| env::consts::ARCH.to_string())
    }
    #[cfg(target_os = "windows")]
    {
        env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| env::consts::ARCH.to_string())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        env::consts::ARCH.to_string()
    }
}

fn run_trim(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn run_trim_in(cwd: &Path, program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Format current UTC time as `YYYY-MM-DD HH:MM:SS UTC` using Howard Hinnant's civil calendar
/// algorithm (zero external crate dependencies).
fn utc_timestamp_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02} {hour:02}:{min:02}:{sec:02} UTC")
}
