//! Subprocess execution, output parsing, and interactive terminal prompts.

use crate::env::sanitize_text;
use crate::report::{CheckResult, CheckStatus};
use rustcv_camera::DeviceInfo;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

/// Maximum log lines retained per check inside the public Markdown report.
const MAX_LOG_LINES: usize = 60;

/// Run a shell/cargo command in `repo_root` and capture sanitized stdout/stderr + duration.
pub fn run_command_check(
    repo_root: &Path,
    stage: &str,
    name: &str,
    program: &str,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> CheckResult {
    let display_cmd = format!("{program} {}", args.join(" "));
    println!("\n[RUN] ({stage}) {name}");
    println!("      $ {display_cmd}");

    let start = Instant::now();
    let mut cmd = Command::new(program);
    cmd.args(args).current_dir(repo_root);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    match cmd.output() {
        Ok(out) => {
            let secs = start.elapsed().as_secs_f64();
            let combined = combine_output(&out.stdout, &out.stderr);
            let sanitized = sanitize_text(&combined, repo_root);
            let excerpt = tail_lines(&sanitized, MAX_LOG_LINES);

            if out.status.success() {
                println!("  -> PASS ({secs:.1}s)");
                CheckResult {
                    stage: stage.to_string(),
                    name: name.to_string(),
                    command: display_cmd,
                    status: CheckStatus::Pass,
                    duration_secs: secs,
                    summary: format!("Exited 0 in {secs:.1}s"),
                    log_excerpt: excerpt,
                }
            } else {
                let code = out.status.code().unwrap_or(-1);
                println!("  -> FAIL (exit {code}, {secs:.1}s)");
                CheckResult {
                    stage: stage.to_string(),
                    name: name.to_string(),
                    command: display_cmd,
                    status: CheckStatus::Fail,
                    duration_secs: secs,
                    summary: format!("Exited with status {code} in {secs:.1}s"),
                    log_excerpt: excerpt,
                }
            }
        }
        Err(err) => {
            let secs = start.elapsed().as_secs_f64();
            println!("  -> FAIL (spawn error: {err})");
            CheckResult {
                stage: stage.to_string(),
                name: name.to_string(),
                command: display_cmd,
                status: CheckStatus::Fail,
                duration_secs: secs,
                summary: format!("Failed to launch `{program}`: {err}"),
                log_excerpt: String::new(),
            }
        }
    }
}

/// Extract key metrics (FPS, dropped frames, jitter) from `rustcv-doctor` stdout for the table.
pub fn summarize_doctor_output(output: &str) -> String {
    let mut parts = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("fps")
            || lower.contains("dropped")
            || lower.contains("jitter")
            || lower.contains("frames:")
            || lower.contains("p99")
        {
            parts.push(trimmed.to_string());
        }
        if parts.len() >= 3 {
            break;
        }
    }
    if parts.is_empty() {
        "Completed hardware capture probe".to_string()
    } else {
        parts.join(" ; ")
    }
}

/// Check if an external tool (such as `cmake` or `nasm`) is available in PATH.
pub fn command_exists(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Read a single trimmed line from stdin after printing `prompt`.
pub fn prompt_line(prompt: &str) -> String {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
    buf.trim().to_string()
}

/// Ask the operator for a Pass / Fail / Skip verdict plus an optional note.
pub fn prompt_verdict(step_title: &str) -> (CheckStatus, String) {
    loop {
        let ans = prompt_line(&format!(
            "  Verdict for \"{step_title}\" — [p]ass / [f]ail / [s]kip: "
        ))
        .to_ascii_lowercase();
        match ans.as_str() {
            "p" | "pass" | "y" | "yes" | "" => {
                let note = prompt_line("  Optional note (press Enter to leave empty): ");
                return (CheckStatus::Pass, note);
            }
            "f" | "fail" | "n" | "no" => {
                let note = prompt_line("  Failure details (describe what went wrong): ");
                return (CheckStatus::Fail, note);
            }
            "s" | "skip" => {
                let note = prompt_line("  Skip reason (e.g., no external USB camera): ");
                return (CheckStatus::Skip, note);
            }
            _ => println!("  Please enter `p`, `f`, or `s`."),
        }
    }
}

/// Ask yes/no with a default choice.
pub fn prompt_yes_no(prompt: &str, default_yes: bool) -> bool {
    let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
    let ans = prompt_line(&format!("{prompt} {hint}: ")).to_ascii_lowercase();
    if ans.is_empty() {
        return default_yes;
    }
    matches!(ans.as_str(), "y" | "yes")
}

/// Let the user pick one device from `devices` by index, or skip (`s`).
pub fn prompt_select_device(
    devices: &[DeviceInfo],
    title: &str,
    default_idx: usize,
    allow_skip: bool,
) -> Option<usize> {
    println!("\n{title}");
    for (i, d) in devices.iter().enumerate() {
        let bus = d.bus_info.as_deref().unwrap_or("n/a");
        println!(
            "  [{i}] {}  (id={}, bus={}, {} modes)",
            d.name,
            d.id,
            bus,
            d.supported_modes.len()
        );
    }

    let suffix = if allow_skip {
        format!("Select index [default={default_idx}, or 's' to skip]: ")
    } else {
        format!("Select index [default={default_idx}]: ")
    };

    loop {
        let ans = prompt_line(&format!("  {suffix}")).to_ascii_lowercase();
        if ans.is_empty() {
            return Some(default_idx);
        }
        if allow_skip && (ans == "s" || ans == "skip") {
            return None;
        }
        if let Ok(idx) = ans.parse::<usize>() {
            if idx < devices.len() {
                return Some(idx);
            }
        }
        println!("  Invalid selection. Enter a number between 0 and {}.", devices.len() - 1);
    }
}

fn combine_output(stdout: &[u8], stderr: &[u8]) -> String {
    let mut s = String::new();
    let out = String::from_utf8_lossy(stdout);
    let err = String::from_utf8_lossy(stderr);
    if !out.trim().is_empty() {
        s.push_str(&out);
    }
    if !err.trim().is_empty() {
        if !s.is_empty() && !s.ends_with('\n') {
            s.push('\n');
        }
        s.push_str(&err);
    }
    s
}

fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max_lines {
        return text.to_string();
    }
    let omitted = lines.len() - max_lines;
    let mut out = format!("... ({omitted} earlier lines omitted) ...\n");
    out.push_str(&lines[lines.len() - max_lines..].join("\n"));
    out
}
