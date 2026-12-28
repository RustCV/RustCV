//! `rustcv-qa` — Guided cross-platform hardware QA harness & public report generator.

mod env;
mod interactive;
mod report;
mod runner;

use env::collect_env;
use report::{merge_reports_in_dir, CheckResult, CheckStatus, DeviceSummary, QaReport};
use runner::{
    command_exists, prompt_select_device, prompt_yes_no, run_command_check, summarize_doctor_output,
};
use rustcv::Camera;
use rustcv_camera::DeviceInfo;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

struct CliArgs {
    release_version: String,
    output_dir: Option<PathBuf>,
    non_interactive: bool,
    skip_baseline: bool,
    merge_only: bool,
    help: bool,
    internal_preview: Option<(String, String)>,
    internal_hotplug_phase1: Option<(String, String)>,
    internal_hotplug_phase2: Option<String>,
    result_file: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            release_version: "v0.5.0".to_string(),
            output_dir: None,
            non_interactive: false,
            skip_baseline: false,
            merge_only: false,
            help: false,
            internal_preview: None,
            internal_hotplug_phase1: None,
            internal_hotplug_phase2: None,
            result_file: None,
        }
    }
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => args.help = true,
            "--version" => {
                args.release_version = it
                    .next()
                    .ok_or_else(|| "--version requires a value (e.g., v0.5.0)".to_string())?;
            }
            "--output-dir" => {
                let p = it
                    .next()
                    .ok_or_else(|| "--output-dir requires a directory path".to_string())?;
                args.output_dir = Some(PathBuf::from(p));
            }
            "--non-interactive" => args.non_interactive = true,
            "--skip-baseline" => args.skip_baseline = true,
            "--merge" => args.merge_only = true,
            "--internal-preview" => {
                let id = it
                    .next()
                    .ok_or_else(|| "--internal-preview requires a device id".to_string())?;
                let res_spec = it
                    .next()
                    .ok_or_else(|| "--internal-preview requires W1xH1,W2xH2".to_string())?;
                args.internal_preview = Some((id, res_spec));
            }
            "--internal-hotplug-phase1" => {
                let id = it
                    .next()
                    .ok_or_else(|| "--internal-hotplug-phase1 requires a device id".to_string())?;
                let name = it
                    .next()
                    .ok_or_else(|| "--internal-hotplug-phase1 requires a device name".to_string())?;
                args.internal_hotplug_phase1 = Some((id, name));
            }
            "--internal-hotplug-phase2" => {
                let id = it
                    .next()
                    .ok_or_else(|| "--internal-hotplug-phase2 requires a device id".to_string())?;
                args.internal_hotplug_phase2 = Some(id);
            }
            "--result-file" => {
                let p = it
                    .next()
                    .ok_or_else(|| "--result-file requires a path".to_string())?;
                args.result_file = Some(PathBuf::from(p));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn print_help() {
    println!(
        "rustcv-qa — Guided cross-platform QA harness & public report generator\n\n\
         USAGE:\n\
           cargo run --release --manifest-path tools/qa/Cargo.toml -- [OPTIONS]\n\n\
         OPTIONS:\n\
           --version <VER>      Release label for report headers (default: v0.5.0)\n\
           --output-dir <DIR>   Output directory (default: docs/test-reports/<VER>)\n\
           --non-interactive    Run automated baseline & non-interactive hardware probes only\n\
           --skip-baseline      Skip Stage 1 cargo test/check/doc baseline and jump to hardware QA\n\
           --merge              Merge all *.json reports in --output-dir into SUMMARY.md\n\
           -h, --help           Show this help message"
    );
}

fn find_repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            print_help();
            return ExitCode::FAILURE;
        }
    };
    if cli.help {
        print_help();
        return ExitCode::SUCCESS;
    }

    // Internal GUI subprocess entrypoints: exit immediately after window closes so the OS
    // reclaims native macOS/X11/Wayland/Win32 windows cleanly before the parent prompts stdin.
    if let Some((id, res_spec)) = cli.internal_preview {
        let Some(rf) = cli.result_file else {
            eprintln!("error: --internal-preview requires --result-file");
            return ExitCode::FAILURE;
        };
        return interactive::child_preview_hotreload(&id, &res_spec, &rf);
    }
    if let Some((id, name)) = cli.internal_hotplug_phase1 {
        let Some(rf) = cli.result_file else {
            eprintln!("error: --internal-hotplug-phase1 requires --result-file");
            return ExitCode::FAILURE;
        };
        return interactive::child_hotplug_phase1(&id, &name, &rf);
    }
    if let Some(id) = cli.internal_hotplug_phase2 {
        let Some(rf) = cli.result_file else {
            eprintln!("error: --internal-hotplug-phase2 requires --result-file");
            return ExitCode::FAILURE;
        };
        return interactive::child_hotplug_phase2(&id, &rf);
    }

    let repo_root = find_repo_root();
    let out_dir = cli.output_dir.unwrap_or_else(|| {
        repo_root
            .join("docs")
            .join("test-reports")
            .join(&cli.release_version)
    });

    if cli.merge_only {
        match merge_reports_in_dir(&out_dir) {
            Ok(md) => {
                let summary_path = out_dir.join("SUMMARY.md");
                if let Err(err) = fs::write(&summary_path, md) {
                    eprintln!("error writing {}: {err}", summary_path.display());
                    return ExitCode::FAILURE;
                }
                println!("Merged cross-platform summary written to: {}", summary_path.display());
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("merge failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let total_start = Instant::now();
    let env_info = collect_env(&repo_root, &cli.release_version);
    println!("============================================================");
    println!("RustCV {} Cross-Platform QA Harness", env_info.release_version);
    println!("Platform : {} ({})", env_info.platform_slug, env_info.os_pretty);
    println!("CPU      : {}", env_info.cpu);
    println!(
        "SIMD     : {} ({} logical CPUs)",
        env_info.simd_backend, env_info.logical_cpus
    );
    println!("Rustc    : {}", env_info.rustc_version);
    println!("Commit   : {}", env_info.git_commit);
    println!("Output   : {}", out_dir.display());
    println!("============================================================");

    let mut checks: Vec<CheckResult> = Vec::new();

    // ── Stage 1: Automated Hardware-Free Baseline ───────────────────────────
    if !cli.skip_baseline {
        run_stage1_baseline(&repo_root, &mut checks, cli.non_interactive);
    } else {
        println!("\n[SKIP] Stage 1 baseline skipped via --skip-baseline.");
    }

    // ── Stage 2: Hardware Discovery & Automated Probes ──────────────────────
    let permission_status = format!("{:?}", Camera::permission_status());
    println!("\n============================================================");
    println!("Stage 2: Hardware Discovery & Quantitative Probes");
    println!("Camera permission status: {permission_status}");
    println!("============================================================");

    let devices: Vec<DeviceInfo> = match Camera::list_devices() {
        Ok(list) => {
            checks.push(CheckResult {
                stage: "Stage 2: Hardware Probes".to_string(),
                name: "Camera device enumeration (list_devices)".to_string(),
                command: "Camera::list_devices()".to_string(),
                status: CheckStatus::Pass,
                duration_secs: 0.0,
                summary: format!("Discovered {} capture-capable camera(s)", list.len()),
                log_excerpt: format_device_list(&list),
            });
            list
        }
        Err(err) => {
            checks.push(CheckResult {
                stage: "Stage 2: Hardware Probes".to_string(),
                name: "Camera device enumeration (list_devices)".to_string(),
                command: "Camera::list_devices()".to_string(),
                status: CheckStatus::Fail,
                duration_secs: 0.0,
                summary: format!("list_devices failed: {err}"),
                log_excerpt: format!("{err}"),
            });
            Vec::new()
        }
    };

    let (primary_idx, usb_idx) = select_target_devices(&devices, cli.non_interactive);
    let device_summaries: Vec<DeviceSummary> = devices
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let role = match (primary_idx == Some(i), usb_idx == Some(i)) {
                (true, true) => "Primary + Detachable USB".to_string(),
                (true, false) => "Primary (Built-in / Default)".to_string(),
                (false, true) => "Detachable USB (Hot-Plug Target)".to_string(),
                (false, false) => "Secondary".to_string(),
            };
            DeviceSummary {
                index: d.index,
                name: d.name.clone(),
                bus_info: d.bus_info.clone().unwrap_or_else(|| "n/a".to_string()),
                mode_count: d.supported_modes.len(),
                role,
            }
        })
        .collect();

    // Run `rustcv-doctor --no-capture` always, plus live probes if a camera exists.
    checks.push(run_command_check(
        &repo_root,
        "Stage 2: Hardware Probes",
        "rustcv-doctor (--no-capture)",
        "cargo",
        &["run", "-p", "rustcv-doctor", "--release", "--", "--no-capture"],
        &[],
    ));

    if let Some(p_idx) = primary_idx {
        let primary = &devices[p_idx];
        let mut doc_default = run_command_check(
            &repo_root,
            "Stage 2: Hardware Probes",
            &format!("rustcv-doctor 3s probe ({})", primary.name),
            "cargo",
            &[
                "run",
                "-p",
                "rustcv-doctor",
                "--release",
                "--",
                "--device",
                &primary.id,
                "--duration",
                "3",
            ],
            &[],
        );
        if doc_default.status == CheckStatus::Pass {
            doc_default.summary = summarize_doctor_output(&doc_default.log_excerpt);
        }
        checks.push(doc_default);

        let mut doc_hd = run_command_check(
            &repo_root,
            "Stage 2: Hardware Probes",
            &format!(
                "rustcv-doctor 720p --max-fps parallel 5s soak ({})",
                primary.name
            ),
            "cargo",
            &[
                "run",
                "-p",
                "rustcv-doctor",
                "--release",
                "--features",
                "rustcv-camera/parallel",
                "--",
                "--device",
                &primary.id,
                "--width",
                "1280",
                "--height",
                "720",
                "--max-fps",
                "--duration",
                "5",
            ],
            &[],
        );
        if doc_hd.status == CheckStatus::Pass {
            doc_hd.summary = summarize_doctor_output(&doc_hd.log_excerpt);
        }
        checks.push(doc_hd);

        checks.push(run_command_check(
            &repo_root,
            "Stage 2: Hardware Probes",
            "CameraControls synchronous probe",
            "cargo",
            &["run", "--example", "camera_controls_demo", "-p", "rustcv"],
            &[],
        ));
    }

    // ── Stage 3: Guided Interactive & Destructive Hardware Verification ─────
    if !cli.non_interactive {
        if let Some(p_idx) = primary_idx {
            checks.push(interactive::run_preview_hotreload_test(&devices[p_idx]));
        }
        if let Some(u_idx) = usb_idx {
            // If user selected a separate USB camera (different from primary), also offer preview check on it.
            if primary_idx != Some(u_idx)
                && prompt_yes_no(
                    &format!(
                        "Also run live preview & hot-reload on detachable USB camera '{}'?",
                        devices[u_idx].name
                    ),
                    true,
                )
            {
                checks.push(interactive::run_preview_hotreload_test(&devices[u_idx]));
            }
            checks.push(interactive::run_usb_hotplug_recovery_test(&devices[u_idx]));
        } else {
            checks.push(CheckResult {
                stage: "Stage 3: Interactive Hardware".to_string(),
                name: "USB hot-unplug & replug auto-recovery".to_string(),
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Skip,
                duration_secs: 0.0,
                summary: "No detachable USB camera selected".to_string(),
                log_excerpt: String::new(),
            });
        }

        checks.push(interactive::run_multi_camera_test(&devices));
        checks.push(interactive::run_permission_interactive_check());
    }

    // ── Stage 4: Write Public Markdown & JSON Reports ───────────────────────
    let report = QaReport {
        env: env_info,
        permission_status,
        devices: device_summaries,
        checks,
        total_duration_secs: total_start.elapsed().as_secs_f64(),
    };

    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create output directory {}: {err}", out_dir.display());
        return ExitCode::FAILURE;
    }

    let md_path = out_dir.join(format!("{}.md", report.env.platform_slug));
    let json_path = out_dir.join(format!("{}.json", report.env.platform_slug));
    if let Err(err) = fs::write(&md_path, report.to_markdown()) {
        eprintln!("failed to write {}: {err}", md_path.display());
        return ExitCode::FAILURE;
    }
    if let Err(err) = fs::write(&json_path, report.to_json()) {
        eprintln!("failed to write {}: {err}", json_path.display());
        return ExitCode::FAILURE;
    }

    // Auto-update SUMMARY.md whenever reports exist in out_dir.
    if let Ok(summary_md) = merge_reports_in_dir(&out_dir) {
        let _ = fs::write(out_dir.join("SUMMARY.md"), summary_md);
    }

    let (pass, fail, skip) = report.counts();
    println!("\n============================================================");
    println!(
        "QA COMPLETE — Verdict: {} (pass={pass}, fail={fail}, skip={skip}, {:.1}s)",
        report.verdict(),
        report.total_duration_secs
    );
    println!("Public Markdown report : {}", md_path.display());
    println!("Machine JSON report    : {}", json_path.display());
    println!("Cross-platform summary : {}", out_dir.join("SUMMARY.md").display());
    println!("============================================================");

    if fail == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_stage1_baseline(repo_root: &Path, checks: &mut Vec<CheckResult>, non_interactive: bool) {
    let stage = "Stage 1: Automated Baseline";

    checks.push(run_command_check(
        repo_root,
        stage,
        "Workspace unit, Golden Reference, SIMD & zero-alloc tests",
        "cargo",
        &["test", "--workspace"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature test: --no-default-features (pure core)",
        "cargo",
        &["test", "-p", "rustcv", "--no-default-features"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature check: headless --features camera",
        "cargo",
        &["check", "-p", "rustcv", "--no-default-features", "--features", "camera"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature test: --no-default-features --features parallel,ndarray",
        "cargo",
        &[
            "test",
            "-p",
            "rustcv",
            "--no-default-features",
            "--features",
            "parallel,ndarray",
        ],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "SIMD bit-exact parity (rustcv::simd)",
        "cargo",
        &["test", "-p", "rustcv", "--test", "simd_parity"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "SIMD bit-exact parity (rustcv_camera::simd)",
        "cargo",
        &["test", "-p", "rustcv-camera", "simd::tests"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Parallel bit-exact parity & 0-alloc gate (parallel,ndarray)",
        "cargo",
        &[
            "test",
            "-p",
            "rustcv",
            "--features",
            "parallel,ndarray",
            "--test",
            "parallel_parity",
            "--test",
            "zero_alloc",
        ],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature test: rustcv-camera --features parallel",
        "cargo",
        &["test", "-p", "rustcv-camera", "--features", "parallel"],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature test: --no-default-features --features ttf-font",
        "cargo",
        &[
            "test",
            "-p",
            "rustcv",
            "--no-default-features",
            "--features",
            "ttf-font",
            "--lib",
            "--test",
            "drawing_unit",
        ],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Feature check: --features ttf-font,tracing,parallel,ndarray",
        "cargo",
        &[
            "check",
            "-p",
            "rustcv",
            "--features",
            "ttf-font,tracing,parallel,ndarray",
        ],
        &[],
    ));

    if command_exists("cmake") && command_exists("nasm") {
        checks.push(run_command_check(
            repo_root,
            stage,
            "Feature test: --features turbojpeg",
            "cargo",
            &["test", "-p", "rustcv-camera", "--features", "turbojpeg"],
            &[],
        ));
    } else {
        checks.push(CheckResult {
            stage: stage.to_string(),
            name: "Feature test: --features turbojpeg".to_string(),
            command: "cargo test -p rustcv-camera --features turbojpeg".to_string(),
            status: CheckStatus::Skip,
            duration_secs: 0.0,
            summary: "cmake and/or nasm not installed in PATH".to_string(),
            log_excerpt: String::new(),
        });
    }

    checks.push(run_command_check(
        repo_root,
        stage,
        "Example: pyramid_hist_demo",
        "cargo",
        &[
            "run",
            "-p",
            "rustcv",
            "--no-default-features",
            "--example",
            "pyramid_hist_demo",
        ],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Example: simd_parallel_demo (--features parallel)",
        "cargo",
        &[
            "run",
            "-p",
            "rustcv",
            "--no-default-features",
            "--features",
            "parallel",
            "--example",
            "simd_parallel_demo",
        ],
        &[],
    ));

    checks.push(run_command_check(
        repo_root,
        stage,
        "Example: dlpack_blob_demo (--features parallel,ndarray)",
        "cargo",
        &[
            "run",
            "-p",
            "rustcv",
            "--no-default-features",
            "--features",
            "parallel,ndarray",
            "--example",
            "dlpack_blob_demo",
        ],
        &[],
    ));

    for (label, pkg, ex) in [
        ("Example: custom_backend_demo", "rustcv", "custom_backend_demo"),
        ("Example: cancel_timeout_rollback_demo", "rustcv", "cancel_timeout_rollback_demo"),
        ("Example: colorimetry_and_limits_demo", "rustcv-camera", "colorimetry_and_limits_demo"),
        ("Example: simulation_demo", "rustcv", "simulation_demo"),
    ] {
        checks.push(run_command_check(
            repo_root,
            stage,
            label,
            "cargo",
            &["run", "--example", ex, "-p", pkg],
            &[],
        ));
    }

    checks.push(run_command_check(
        repo_root,
        stage,
        "Rustdoc strict gate (-D warnings)",
        "cargo",
        &["doc", "--workspace", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
    ));

    // Pure-Rust compiled WASM bundle size check (< 60 KiB, zero Python dependency).
    let wasm_path = repo_root.join("website/public/wasm/rustcv_wasm_demo_bg.wasm");
    let wasm_check = match fs::metadata(&wasm_path) {
        Ok(meta) => {
            let bytes = meta.len();
            let kib = bytes as f64 / 1024.0;
            if bytes < 61_440 {
                CheckResult {
                    stage: stage.to_string(),
                    name: "Website WASM (+simd128) size gate (< 60 KiB)".to_string(),
                    command: "stat website/public/wasm/rustcv_wasm_demo_bg.wasm".to_string(),
                    status: CheckStatus::Pass,
                    duration_secs: 0.0,
                    summary: format!("{bytes} B ({kib:.2} KiB) < 61,440 B"),
                    log_excerpt: format!("path: website/public/wasm/rustcv_wasm_demo_bg.wasm\nsize_bytes: {bytes}"),
                }
            } else {
                CheckResult {
                    stage: stage.to_string(),
                    name: "Website WASM (+simd128) size gate (< 60 KiB)".to_string(),
                    command: "stat website/public/wasm/rustcv_wasm_demo_bg.wasm".to_string(),
                    status: CheckStatus::Fail,
                    duration_secs: 0.0,
                    summary: format!("{bytes} B ({kib:.2} KiB) exceeds 61,440 B limit"),
                    log_excerpt: format!("path: website/public/wasm/rustcv_wasm_demo_bg.wasm\nsize_bytes: {bytes}"),
                }
            }
        }
        Err(err) => CheckResult {
            stage: stage.to_string(),
            name: "Website WASM (+simd128) size gate (< 60 KiB)".to_string(),
            command: "stat website/public/wasm/rustcv_wasm_demo_bg.wasm".to_string(),
            status: CheckStatus::Fail,
            duration_secs: 0.0,
            summary: format!("Failed to read WASM bundle: {err}"),
            log_excerpt: String::new(),
        },
    };
    checks.push(wasm_check);

    if command_exists("cargo-deny") {
        checks.push(run_command_check(
            repo_root,
            stage,
            "Supply-chain & license audit (cargo deny)",
            "cargo",
            &["deny", "check"],
            &[],
        ));
    } else {
        checks.push(CheckResult {
            stage: stage.to_string(),
            name: "Supply-chain & license audit (cargo deny)".to_string(),
            command: "cargo deny check".to_string(),
            status: CheckStatus::Skip,
            duration_secs: 0.0,
            summary: "cargo-deny not installed in PATH".to_string(),
            log_excerpt: String::new(),
        });
    }

    #[cfg(target_os = "linux")]
    {
        if !non_interactive && prompt_yes_no("Run Linux V4L2 vivid kernel driver test (requires `sudo modprobe vivid`)?", false) {
            checks.push(run_command_check(
                repo_root,
                stage,
                "Linux V4L2 vivid integration test",
                "cargo",
                &["test", "-p", "rustcv-camera", "--test", "vivid_v4l2"],
                &[],
            ));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = non_interactive;
}

fn select_target_devices(
    devices: &[DeviceInfo],
    non_interactive: bool,
) -> (Option<usize>, Option<usize>) {
    if devices.is_empty() {
        println!("No physical cameras detected.");
        return (None, None);
    }

    if non_interactive {
        let usb = if devices.len() > 1 { Some(1) } else { Some(0) };
        return (Some(0), usb);
    }

    let primary = prompt_select_device(
        devices,
        "Select PRIMARY camera for doctor & preview tests:",
        0,
        false,
    );

    let default_usb = if devices.len() > 1 { 1 } else { 0 };
    let usb = prompt_select_device(
        devices,
        "Select DETACHABLE USB camera for hot-unplug & replug recovery test:",
        default_usb,
        true,
    );

    (primary, usb)
}

fn format_device_list(devices: &[DeviceInfo]) -> String {
    if devices.is_empty() {
        return "No capture-capable cameras detected.".to_string();
    }
    devices
        .iter()
        .map(|d| {
            let mut dims: Vec<(u32, u32)> = Vec::new();
            for m in &d.supported_modes {
                if !dims.contains(&(m.width, m.height)) {
                    dims.push((m.width, m.height));
                }
            }
            dims.sort_by_key(|&(w, h)| (u64::from(w) * u64::from(h), w, h));
            let res_list = dims
                .iter()
                .map(|(w, h)| format!("{w}x{h}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "[{}] {} | id={} | bus={} | modes={} | resolutions=[{}]",
                d.index,
                d.name,
                d.id,
                d.bus_info.as_deref().unwrap_or("n/a"),
                d.supported_modes.len(),
                res_list
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}
