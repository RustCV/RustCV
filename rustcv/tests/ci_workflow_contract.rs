//! Black-box contract tests for `.github/workflows/` (`ci.yml`, `macos-ci.yml`,
//! `security-verify.yml`, `release.yml`, `website.yml`) and `.github/dependabot.yml`
//! (Issue #46).
//!
//! These tests validate structural YAML sanity, enforce CI coverage invariants
//! (ARM64 NEON QEMU runtime tests, `turbojpeg` clippy + tests, macOS path &
//! feature parity, and 32-bit `i686-unknown-linux-gnu` tests), and guard
//! workflow supply-chain pinning and Dependabot rules without external YAML
//! crate dependencies.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
struct Workflow {
    name: Option<String>,
    top_level_keys: HashSet<String>,
    push_paths: Vec<String>,
    pull_request_paths: Vec<String>,
    jobs: Vec<Job>,
}

#[derive(Debug, Clone, Default)]
struct Job {
    id: String,
    runs_on: Option<String>,
    continue_on_error: bool,
    env: Vec<(String, String)>,
    steps: Vec<Step>,
}

#[derive(Debug, Clone, Default)]
struct Step {
    name: Option<String>,
    if_cond: Option<String>,
    uses: Option<String>,
    continue_on_error: bool,
    env: Vec<(String, String)>,
    with_entries: Vec<(String, String)>,
    run: String,
}

fn github_dir() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent()?;
    let dir = workspace_root.join(".github");
    if dir.is_dir() {
        Some(dir)
    } else {
        None
    }
}

fn workflows_dir() -> Option<PathBuf> {
    let dir = github_dir()?.join("workflows");
    if dir.is_dir() {
        Some(dir)
    } else {
        None
    }
}

fn strip_quotes(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn strip_inline_comment(s: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' => {
                    // YAML treats `#` as a comment when at start or preceded by whitespace.
                    if idx == 0 || bytes[idx - 1].is_ascii_whitespace() {
                        return s[..idx].trim_end();
                    }
                }
                _ => {}
            }
        }
    }
    s.trim_end()
}

fn check_balanced_quotes(line: &str, line_no: usize) -> Result<(), String> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = line.as_bytes();
    let mut idx = 0;

    while idx < bytes.len() {
        let b = bytes[idx];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                // YAML escapes a literal single quote inside '...' as ''.
                if idx + 1 < bytes.len() && bytes[idx + 1] == b'\'' {
                    idx += 1;
                } else {
                    in_single = false;
                }
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' if idx == 0 || bytes[idx - 1].is_ascii_whitespace() => break,
                _ => {}
            }
        }
        idx += 1;
    }

    if in_single || in_double {
        return Err(format!("unbalanced quote at line {line_no}: {line}"));
    }
    Ok(())
}

fn split_key_value(trimmed: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = trimmed.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b':' => {
                    let next_is_space_or_eol =
                        idx + 1 == bytes.len() || bytes[idx + 1] == b' ' || bytes[idx + 1] == b'\t';
                    if next_is_space_or_eol {
                        let key = trimmed[..idx].trim();
                        let val = trimmed[idx + 1..].trim();
                        if !key.is_empty() {
                            return Some((key, val));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn is_block_scalar_indicator(val: &str) -> bool {
    let v = strip_inline_comment(val).trim();
    matches!(v, "|" | "|-" | "|+" | ">" | ">-" | ">+")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopSection {
    None,
    On,
    Jobs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnSubSection {
    None,
    Push,
    PullRequest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobSubSection {
    None,
    Env,
    Steps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepSubSection {
    None,
    Env,
    With,
}

fn parse_workflow(content: &str) -> Result<Workflow, String> {
    if content.trim().is_empty() {
        return Err("workflow file is empty".to_string());
    }

    let mut wf = Workflow::default();
    let mut top = TopSection::None;
    let mut on_sub = OnSubSection::None;
    let mut in_on_paths = false;

    let mut current_job: Option<Job> = None;
    let mut job_sub = JobSubSection::None;
    let mut job_indent: Option<usize> = None;

    let mut current_step: Option<Step> = None;
    let mut step_sub = StepSubSection::None;
    let mut step_list_indent: Option<usize> = None;

    let mut block_scalar_parent_indent: Option<usize> = None;
    let mut block_scalar_target_is_step_run = false;

    for (zero_idx, raw_line) in content.lines().enumerate() {
        let line_no = zero_idx + 1;
        let line = raw_line.trim_end_matches('\r');

        // Structural tab check across the entire file (indentation cannot use tabs).
        if line
            .chars()
            .take_while(|c| c.is_whitespace())
            .any(|c| c == '\t')
        {
            return Err(format!("tab indentation detected at line {line_no}"));
        }

        let indent = line.bytes().take_while(|&b| b == b' ').count();
        let trimmed_start = &line[indent..];

        // Handle active YAML block scalar (`|` / `>`).
        if let Some(parent_indent) = block_scalar_parent_indent {
            if trimmed_start.is_empty() || indent > parent_indent {
                if block_scalar_target_is_step_run {
                    if let Some(step) = current_step.as_mut() {
                        if !step.run.is_empty() {
                            step.run.push('\n');
                        }
                        step.run.push_str(trimmed_start);
                    }
                }
                continue;
            }
            block_scalar_parent_indent = None;
            block_scalar_target_is_step_run = false;
        }

        if trimmed_start.is_empty() || trimmed_start.starts_with('#') {
            continue;
        }

        check_balanced_quotes(line, line_no)?;
        let clean = strip_inline_comment(trimmed_start);
        if clean.is_empty() {
            continue;
        }

        // Top-level keys (indent == 0)
        if indent == 0 {
            if let Some(step) = current_step.take() {
                if let Some(job) = current_job.as_mut() {
                    job.steps.push(step);
                }
            }
            if let Some(job) = current_job.take() {
                wf.jobs.push(job);
            }
            job_sub = JobSubSection::None;
            step_sub = StepSubSection::None;
            step_list_indent = None;
            on_sub = OnSubSection::None;
            in_on_paths = false;

            if let Some((key, val)) = split_key_value(clean) {
                wf.top_level_keys.insert(key.to_string());
                match key {
                    "name" => {
                        wf.name = Some(strip_quotes(val).to_string());
                        top = TopSection::None;
                    }
                    "on" => {
                        top = TopSection::On;
                    }
                    "jobs" => {
                        top = TopSection::Jobs;
                    }
                    _ => {
                        top = TopSection::None;
                        if is_block_scalar_indicator(val) {
                            block_scalar_parent_indent = Some(indent);
                        }
                    }
                }
            }
            continue;
        }

        match top {
            TopSection::On => {
                if indent == 2 {
                    in_on_paths = false;
                    if let Some((key, _)) = split_key_value(clean) {
                        on_sub = match key {
                            "push" => OnSubSection::Push,
                            "pull_request" => OnSubSection::PullRequest,
                            _ => OnSubSection::None,
                        };
                    }
                } else if indent == 4 {
                    if let Some((key, val)) = split_key_value(clean) {
                        if key == "paths" {
                            in_on_paths = true;
                            if val.starts_with('[') && val.ends_with(']') {
                                for item in val[1..val.len() - 1].split(',') {
                                    let p = strip_quotes(item).to_string();
                                    if !p.is_empty() {
                                        match on_sub {
                                            OnSubSection::Push => wf.push_paths.push(p),
                                            OnSubSection::PullRequest => {
                                                wf.pull_request_paths.push(p)
                                            }
                                            OnSubSection::None => {}
                                        }
                                    }
                                }
                                in_on_paths = false;
                            }
                        } else {
                            in_on_paths = false;
                        }
                    }
                } else if indent > 4 && in_on_paths {
                    if let Some(rest) = clean.strip_prefix("- ") {
                        let p = strip_quotes(rest).to_string();
                        match on_sub {
                            OnSubSection::Push => wf.push_paths.push(p),
                            OnSubSection::PullRequest => wf.pull_request_paths.push(p),
                            OnSubSection::None => {}
                        }
                    }
                }
            }
            TopSection::Jobs => {
                let ji = *job_indent.get_or_insert(indent);
                if indent == ji {
                    if let Some(step) = current_step.take() {
                        if let Some(job) = current_job.as_mut() {
                            job.steps.push(step);
                        }
                    }
                    if let Some(job) = current_job.take() {
                        wf.jobs.push(job);
                    }
                    job_sub = JobSubSection::None;
                    step_sub = StepSubSection::None;
                    step_list_indent = None;

                    if let Some((key, _)) = split_key_value(clean) {
                        current_job = Some(Job {
                            id: key.to_string(),
                            ..Default::default()
                        });
                    }
                    continue;
                }

                let Some(job) = current_job.as_mut() else {
                    continue;
                };

                // Direct child properties of a job (typically indent == ji + 2)
                if indent == ji + 2 {
                    if let Some(step) = current_step.take() {
                        job.steps.push(step);
                    }
                    step_sub = StepSubSection::None;
                    step_list_indent = None;

                    if let Some((key, val)) = split_key_value(clean) {
                        match key {
                            "runs-on" => {
                                job.runs_on = Some(strip_quotes(val).to_string());
                                job_sub = JobSubSection::None;
                            }
                            "continue-on-error" => {
                                job.continue_on_error = strip_quotes(val) == "true";
                                job_sub = JobSubSection::None;
                            }
                            "env" => {
                                job_sub = JobSubSection::Env;
                            }
                            "steps" => {
                                job_sub = JobSubSection::Steps;
                            }
                            _ => {
                                job_sub = JobSubSection::None;
                                if is_block_scalar_indicator(val) {
                                    block_scalar_parent_indent = Some(indent);
                                }
                            }
                        }
                    }
                    continue;
                }

                match job_sub {
                    JobSubSection::Env => {
                        if let Some((key, val)) = split_key_value(clean) {
                            job.env
                                .push((key.to_string(), strip_quotes(val).to_string()));
                        }
                    }
                    JobSubSection::Steps => {
                        let is_list_item = clean == "-" || clean.starts_with("- ");
                        if is_list_item && step_list_indent.is_none_or(|si| indent <= si) {
                            if let Some(step) = current_step.take() {
                                job.steps.push(step);
                            }
                            step_list_indent = Some(indent);
                            step_sub = StepSubSection::None;
                            let mut step = Step::default();
                            if let Some(rest) = clean.strip_prefix("- ") {
                                if let Some((key, val)) = split_key_value(rest.trim_start()) {
                                    apply_step_kv(
                                        &mut step,
                                        key,
                                        val,
                                        indent,
                                        &mut step_sub,
                                        &mut block_scalar_parent_indent,
                                        &mut block_scalar_target_is_step_run,
                                    );
                                }
                            }
                            current_step = Some(step);
                            continue;
                        }

                        let Some(step) = current_step.as_mut() else {
                            continue;
                        };
                        let si = step_list_indent.unwrap_or(indent);

                        if indent == si + 2 {
                            step_sub = StepSubSection::None;
                            if let Some((key, val)) = split_key_value(clean) {
                                apply_step_kv(
                                    step,
                                    key,
                                    val,
                                    indent,
                                    &mut step_sub,
                                    &mut block_scalar_parent_indent,
                                    &mut block_scalar_target_is_step_run,
                                );
                            }
                        } else if indent > si + 2 {
                            match step_sub {
                                StepSubSection::Env => {
                                    if let Some((key, val)) = split_key_value(clean) {
                                        step.env
                                            .push((key.to_string(), strip_quotes(val).to_string()));
                                    }
                                }
                                StepSubSection::With => {
                                    if let Some((key, val)) = split_key_value(clean) {
                                        step.with_entries
                                            .push((key.to_string(), strip_quotes(val).to_string()));
                                    }
                                }
                                StepSubSection::None => {
                                    if let Some((_, val)) = split_key_value(clean) {
                                        if is_block_scalar_indicator(val) {
                                            block_scalar_parent_indent = Some(indent);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    JobSubSection::None => {
                        if let Some((_, val)) = split_key_value(clean) {
                            if is_block_scalar_indicator(val) {
                                block_scalar_parent_indent = Some(indent);
                            }
                        }
                    }
                }
            }
            TopSection::None => {
                if let Some((_, val)) = split_key_value(clean) {
                    if is_block_scalar_indicator(val) {
                        block_scalar_parent_indent = Some(indent);
                    }
                }
            }
        }
    }

    if let Some(step) = current_step.take() {
        if let Some(job) = current_job.as_mut() {
            job.steps.push(step);
        }
    }
    if let Some(job) = current_job.take() {
        wf.jobs.push(job);
    }

    for required_key in ["name", "on", "jobs"] {
        if !wf.top_level_keys.contains(required_key) {
            return Err(format!("missing required top-level key `{required_key}:`"));
        }
    }
    if wf.name.as_deref().is_none_or(|n| n.trim().is_empty()) {
        return Err("workflow `name:` must be non-empty".to_string());
    }
    if wf.jobs.is_empty() {
        return Err("workflow defines zero jobs".to_string());
    }

    Ok(wf)
}

fn apply_step_kv(
    step: &mut Step,
    key: &str,
    val: &str,
    indent: usize,
    step_sub: &mut StepSubSection,
    block_scalar_parent_indent: &mut Option<usize>,
    block_scalar_target_is_step_run: &mut bool,
) {
    match key {
        "name" => step.name = Some(strip_quotes(val).to_string()),
        "if" => step.if_cond = Some(strip_quotes(val).to_string()),
        "uses" => step.uses = Some(strip_quotes(val).to_string()),
        "continue-on-error" => step.continue_on_error = strip_quotes(val) == "true",
        "env" => *step_sub = StepSubSection::Env,
        "with" => *step_sub = StepSubSection::With,
        "run" => {
            if is_block_scalar_indicator(val) {
                *block_scalar_parent_indent = Some(indent);
                *block_scalar_target_is_step_run = true;
            } else {
                step.run = strip_quotes(val).to_string();
            }
        }
        _ => {
            if is_block_scalar_indicator(val) {
                *block_scalar_parent_indent = Some(indent);
                *block_scalar_target_is_step_run = false;
            }
        }
    }
}

fn normalize_shell_commands(script: &str) -> Vec<String> {
    let joined = script.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut cmds = Vec::new();
    for line in joined.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for part in trimmed.split("&&") {
            for stmt in part.split(';') {
                let normalized = stmt.split_whitespace().collect::<Vec<_>>().join(" ");
                if !normalized.is_empty() {
                    cmds.push(normalized);
                }
            }
        }
    }
    cmds
}

fn has_cargo_subcommand(
    script: &str,
    subcmd: &str,
    package: Option<&str>,
    required_features: &[&str],
    target: Option<&str>,
    require_no_default_features: bool,
    require_deny_warnings: bool,
) -> bool {
    for cmd in normalize_shell_commands(script) {
        let tokens: Vec<&str> = cmd.split_whitespace().map(strip_quotes).collect();
        let Some(cargo_idx) = tokens.iter().position(|&t| t == "cargo") else {
            continue;
        };
        if tokens.get(cargo_idx + 1).copied() != Some(subcmd) {
            continue;
        }

        let mut pkg_ok = package.is_none();
        let mut target_ok = target.is_none();
        let mut no_default_ok = !require_no_default_features;
        let mut deny_warnings_ok = !require_deny_warnings;
        let mut features: HashSet<String> = HashSet::new();

        let mut i = cargo_idx + 2;
        while i < tokens.len() {
            let tok = tokens[i];
            if let Some(pkg) = package {
                if (tok == "-p" || tok == "--package") && tokens.get(i + 1).copied() == Some(pkg) {
                    pkg_ok = true;
                    i += 2;
                    continue;
                }
                if tok == format!("-p={pkg}") || tok == format!("--package={pkg}") {
                    pkg_ok = true;
                    i += 1;
                    continue;
                }
            }

            if let Some(tgt) = target {
                if tok == "--target" && tokens.get(i + 1).copied() == Some(tgt) {
                    target_ok = true;
                    i += 2;
                    continue;
                }
                if tok == format!("--target={tgt}") {
                    target_ok = true;
                    i += 1;
                    continue;
                }
            }

            if tok == "--no-default-features" {
                no_default_ok = true;
            }

            if tok == "--features" {
                if let Some(list) = tokens.get(i + 1) {
                    for feat in strip_quotes(list).split(',') {
                        if !feat.is_empty() {
                            features.insert(feat.to_string());
                        }
                    }
                    i += 2;
                    continue;
                }
            } else if let Some(list) = tok.strip_prefix("--features=") {
                for feat in strip_quotes(list).split(',') {
                    if !feat.is_empty() {
                        features.insert(feat.to_string());
                    }
                }
            }

            if tok == "-Dwarnings"
                || (tok == "-D" && tokens.get(i + 1).copied() == Some("warnings"))
            {
                deny_warnings_ok = true;
            }

            i += 1;
        }

        let features_ok = required_features.iter().all(|f| features.contains(*f));
        if pkg_ok && target_ok && no_default_ok && deny_warnings_ok && features_ok {
            return true;
        }
    }
    false
}

fn job_or_step_env_contains(job: &Job, step: &Step, key: &str, needle: &str) -> bool {
    let in_job = job.env.iter().any(|(k, v)| k == key && v.contains(needle));
    let in_step = step.env.iter().any(|(k, v)| k == key && v.contains(needle));
    let in_run = step
        .run
        .lines()
        .any(|line| line.contains(key) && line.contains(needle));
    in_job || in_step || in_run
}

fn job_installs_apt_package(job: &Job, pkg: &str) -> bool {
    job.steps.iter().any(|s| {
        !s.continue_on_error
            && normalize_shell_commands(&s.run).iter().any(|cmd| {
                cmd.contains("apt-get install")
                    && cmd.split_whitespace().any(|t| strip_quotes(t) == pkg)
            })
    })
}

fn job_has_rust_target(job: &Job, target: &str) -> bool {
    job.steps.iter().any(|s| {
        let is_rust_toolchain = s
            .uses
            .as_deref()
            .is_some_and(|u| u.starts_with("dtolnay/rust-toolchain"));
        let in_with = is_rust_toolchain
            && s.with_entries
                .iter()
                .any(|(k, v)| k == "targets" && v.split([',', ' ']).any(|t| t.trim() == target));
        let in_run = normalize_shell_commands(&s.run).iter().any(|cmd| {
            cmd.contains("rustup target add") && cmd.split_whitespace().any(|t| t == target)
        });
        in_with || in_run
    })
}

fn step_label(step: &Step) -> &str {
    step.name.as_deref().unwrap_or("<unnamed step>")
}

// ---------------------------------------------------------------------------
// Policy Validators (shared between live workflow tests & negative unit tests)
// ---------------------------------------------------------------------------

fn validate_aarch64_cross(wf: &Workflow) -> Result<(), String> {
    let job = wf
        .jobs
        .iter()
        .find(|j| j.id == "aarch64-cross")
        .ok_or_else(|| "missing `aarch64-cross` job".to_string())?;
    if job.continue_on_error {
        return Err("`aarch64-cross` must not set `continue-on-error: true`".to_string());
    }
    if !job_installs_apt_package(job, "qemu-user") {
        return Err("`aarch64-cross` must install `qemu-user`".to_string());
    }
    if !job_has_rust_target(job, "aarch64-unknown-linux-gnu") {
        return Err("`aarch64-cross` must install `aarch64-unknown-linux-gnu` target".to_string());
    }

    let rustcv_test_step = job
        .steps
        .iter()
        .find(|s| {
            !s.continue_on_error
                && has_cargo_subcommand(
                    &s.run,
                    "test",
                    Some("rustcv"),
                    &["parallel", "ndarray"],
                    Some("aarch64-unknown-linux-gnu"),
                    true,
                    false,
                )
        })
        .ok_or_else(|| {
            "`aarch64-cross` must run `cargo test -p rustcv --no-default-features --features parallel,ndarray --target aarch64-unknown-linux-gnu` without `continue-on-error: true`".to_string()
        })?;

    let camera_test_step = job
        .steps
        .iter()
        .find(|s| {
            !s.continue_on_error
                && has_cargo_subcommand(
                    &s.run,
                    "test",
                    Some("rustcv-camera"),
                    &["parallel"],
                    Some("aarch64-unknown-linux-gnu"),
                    false,
                    false,
                )
        })
        .ok_or_else(|| {
            "`aarch64-cross` must run `cargo test -p rustcv-camera --features parallel --target aarch64-unknown-linux-gnu` without `continue-on-error: true`".to_string()
        })?;

    for (label, step) in [
        ("rustcv", rustcv_test_step),
        ("rustcv-camera", camera_test_step),
    ] {
        let step_name = step_label(step);
        if !job_or_step_env_contains(
            job,
            step,
            "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER",
            "aarch64-linux-gnu-gcc",
        ) {
            return Err(format!(
                "`aarch64-cross` {label} test step `{step_name}` must configure `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER`"
            ));
        }
        if !job_or_step_env_contains(
            job,
            step,
            "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER",
            "qemu-aarch64",
        ) {
            return Err(format!(
                "`aarch64-cross` {label} test step `{step_name}` must configure `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER` with `qemu-aarch64`"
            ));
        }
    }
    Ok(())
}

fn validate_turbojpeg_in_test_job(wf: &Workflow) -> Result<(), String> {
    let job = wf
        .jobs
        .iter()
        .find(|j| j.id == "test")
        .ok_or_else(|| "missing `test` job".to_string())?;
    if job.continue_on_error {
        return Err("`test` job must not set `continue-on-error: true`".to_string());
    }

    let has_cmake_and_nasm = job.steps.iter().any(|s| {
        let on_ubuntu = s
            .if_cond
            .as_deref()
            .is_some_and(|c| c.contains("ubuntu-latest"));
        let installs_both = normalize_shell_commands(&s.run).iter().any(|cmd| {
            cmd.contains("apt-get install")
                && cmd.split_whitespace().any(|t| strip_quotes(t) == "cmake")
                && cmd.split_whitespace().any(|t| strip_quotes(t) == "nasm")
        });
        !s.continue_on_error && on_ubuntu && installs_both
    });
    if !has_cmake_and_nasm {
        return Err(
            "`test` job must install `cmake` and `nasm` on `ubuntu-latest` without `continue-on-error: true`".to_string(),
        );
    }

    let has_camera_test = job.steps.iter().any(|s| {
        !s.continue_on_error
            && has_cargo_subcommand(
                &s.run,
                "test",
                Some("rustcv-camera"),
                &["turbojpeg"],
                None,
                false,
                false,
            )
    });
    if !has_camera_test {
        return Err(
            "`test` job must run `cargo test -p rustcv-camera --features turbojpeg` without `continue-on-error: true`".to_string(),
        );
    }

    let has_rustcv_test = job.steps.iter().any(|s| {
        !s.continue_on_error
            && has_cargo_subcommand(
                &s.run,
                "test",
                Some("rustcv"),
                &["turbojpeg"],
                None,
                false,
                false,
            )
    });
    if !has_rustcv_test {
        return Err(
            "`test` job must run `cargo test -p rustcv --features turbojpeg` without `continue-on-error: true`".to_string(),
        );
    }

    let has_camera_clippy = job.steps.iter().any(|s| {
        !s.continue_on_error
            && has_cargo_subcommand(
                &s.run,
                "clippy",
                Some("rustcv-camera"),
                &["turbojpeg"],
                None,
                false,
                true,
            )
    });
    if !has_camera_clippy {
        return Err(
            "`test` job must run `cargo clippy -p rustcv-camera --features turbojpeg ... -- -D warnings` without `continue-on-error: true`".to_string(),
        );
    }

    let has_rustcv_clippy = job.steps.iter().any(|s| {
        !s.continue_on_error
            && has_cargo_subcommand(
                &s.run,
                "clippy",
                Some("rustcv"),
                &["turbojpeg"],
                None,
                false,
                true,
            )
    });
    if !has_rustcv_clippy {
        return Err(
            "`test` job must run `cargo clippy -p rustcv --features turbojpeg... -- -D warnings` without `continue-on-error: true`".to_string(),
        );
    }

    Ok(())
}

fn validate_32bit_runtime_tests(wf: &Workflow) -> Result<(), String> {
    let job = wf
        .jobs
        .iter()
        .find(|j| {
            j.steps.iter().any(|s| {
                has_cargo_subcommand(
                    &s.run,
                    "test",
                    None,
                    &[],
                    Some("i686-unknown-linux-gnu"),
                    false,
                    false,
                )
            })
        })
        .ok_or_else(|| {
            "missing job running `cargo test ... --target i686-unknown-linux-gnu`".to_string()
        })?;

    if job.continue_on_error {
        return Err("32-bit test job must not set `continue-on-error: true`".to_string());
    }
    if job.runs_on.as_deref() != Some("ubuntu-latest") {
        return Err("32-bit test job must run on `ubuntu-latest`".to_string());
    }
    if !job_installs_apt_package(job, "gcc-multilib")
        || !job_installs_apt_package(job, "libc6-dev-i386")
    {
        return Err("32-bit test job must install `gcc-multilib` and `libc6-dev-i386`".to_string());
    }
    if !job_has_rust_target(job, "i686-unknown-linux-gnu") {
        return Err(
            "32-bit test job must configure `i686-unknown-linux-gnu` Rust target".to_string(),
        );
    }
    let has_non_advisory_test = job.steps.iter().any(|s| {
        !s.continue_on_error
            && has_cargo_subcommand(
                &s.run,
                "test",
                Some("rustcv"),
                &[],
                Some("i686-unknown-linux-gnu"),
                false,
                false,
            )
    });
    if !has_non_advisory_test {
        return Err(
            "32-bit test job must run `cargo test -p rustcv ... --target i686-unknown-linux-gnu` without `continue-on-error: true`".to_string(),
        );
    }

    Ok(())
}

fn validate_macos_ci(wf: &Workflow) -> Result<(), String> {
    if wf.push_paths.is_empty() || wf.pull_request_paths.is_empty() {
        return Err(
            "`macos-ci.yml` must define both `on.push.paths` and `on.pull_request.paths`"
                .to_string(),
        );
    }

    let push_set: BTreeSet<&str> = wf.push_paths.iter().map(String::as_str).collect();
    let pr_set: BTreeSet<&str> = wf.pull_request_paths.iter().map(String::as_str).collect();
    if push_set != pr_set || wf.push_paths.len() != wf.pull_request_paths.len() {
        return Err(format!(
            "`on.push.paths` and `on.pull_request.paths` are out of sync: push={:?}, pull_request={:?}",
            wf.push_paths, wf.pull_request_paths
        ));
    }

    let required_paths = [
        "rustcv/src/simd/neon.rs",
        "rustcv-camera/src/simd/neon.rs",
        "rustcv/src/imgproc/**",
        "rustcv/src/core/**",
        "rustcv-camera/src/decode/**",
    ];
    for p in required_paths {
        if !push_set.contains(p) {
            return Err(format!("`macos-ci.yml` missing trigger path `{p}`"));
        }
    }

    let job = wf
        .jobs
        .iter()
        .find(|j| j.runs_on.as_deref().is_some_and(|r| r.starts_with("macos")))
        .ok_or_else(|| "missing macOS job in `macos-ci.yml`".to_string())?;
    if job.continue_on_error {
        return Err("macOS CI job must not set `continue-on-error: true`".to_string());
    }

    let checks = [
        ("clippy", "rustcv", &["parallel", "ndarray"][..], true),
        ("clippy", "rustcv-camera", &["parallel"][..], true),
        ("test", "rustcv", &["parallel", "ndarray"][..], false),
        ("test", "rustcv-camera", &["parallel"][..], false),
    ];
    for (subcmd, pkg, feats, deny_warn) in checks {
        let ok = job.steps.iter().any(|s| {
            !s.continue_on_error
                && has_cargo_subcommand(&s.run, subcmd, Some(pkg), feats, None, false, deny_warn)
        });
        if !ok {
            return Err(format!(
                "`macos-ci.yml` missing non-advisory `cargo {subcmd} -p {pkg} --features {}`",
                feats.join(",")
            ));
        }
    }

    Ok(())
}

fn validate_security_verify_ci(wf: &Workflow) -> Result<(), String> {
    if wf.push_paths.is_empty() || wf.pull_request_paths.is_empty() {
        return Err(
            "`security-verify.yml` must define both `on.push.paths` and `on.pull_request.paths`"
                .to_string(),
        );
    }

    let push_set: BTreeSet<&str> = wf.push_paths.iter().map(String::as_str).collect();
    let pr_set: BTreeSet<&str> = wf.pull_request_paths.iter().map(String::as_str).collect();
    if push_set != pr_set || wf.push_paths.len() != wf.pull_request_paths.len() {
        return Err(format!(
            "`security-verify.yml` paths are out of sync: push={:?}, pull_request={:?}",
            wf.push_paths, wf.pull_request_paths
        ));
    }

    for required in [
        "rustcv/src/core/**",
        "rustcv/src/imgproc/**",
        "rustcv/src/imgcodecs/**",
        "rustcv-camera/src/decode/**",
        "tools/fuzz/**",
    ] {
        if !push_set.contains(required) {
            return Err(format!(
                "`security-verify.yml` missing trigger path `{required}`"
            ));
        }
    }

    for job_id in ["miri", "fuzz-smoke"] {
        let job = wf
            .jobs
            .iter()
            .find(|j| j.id == job_id)
            .ok_or_else(|| format!("`security-verify.yml` missing `{job_id}` job"))?;
        if job.continue_on_error {
            return Err(format!(
                "`security-verify.yml` job `{job_id}` must not set `continue-on-error: true`"
            ));
        }
    }

    Ok(())
}

fn is_full_commit_sha(git_ref: &str) -> bool {
    git_ref.len() == 40
        && git_ref
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_workflow_supply_chain(file_name: &str, wf: &Workflow) -> Result<(), String> {
    if !wf.top_level_keys.contains("permissions") {
        return Err(format!(
            "`{file_name}` must declare top-level `permissions:` for least-privilege tokens"
        ));
    }

    for job in &wf.jobs {
        for step in &job.steps {
            let Some(uses) = step.uses.as_deref() else {
                continue;
            };
            if uses.starts_with("./") {
                continue;
            }
            let Some((_, git_ref)) = uses.rsplit_once('@') else {
                return Err(format!(
                    "`{file_name}` job `{}` uses action `{uses}` without an `@<sha>` pin",
                    job.id
                ));
            };
            if !is_full_commit_sha(git_ref) {
                return Err(format!(
                    "`{file_name}` job `{}` uses `{uses}`, which is not pinned to a 40-char lowercase commit SHA",
                    job.id
                ));
            }
        }
    }

    Ok(())
}

fn check_dependabot_schedule(interval: Option<&str>, has_day: bool) -> Result<(), String> {
    if interval == Some("monthly") && has_day {
        return Err(
            "`dependabot.yml` schedule cannot specify `day:` when `interval` is `monthly`"
                .to_string(),
        );
    }
    Ok(())
}

fn validate_dependabot_config(content: &str) -> Result<(), String> {
    if content.trim().is_empty() {
        return Err("`dependabot.yml` is empty".to_string());
    }

    let mut has_version_2 = false;
    let mut in_updates = false;
    let mut update_item_indent: Option<usize> = None;
    let mut in_ignore_indent: Option<usize> = None;
    let mut in_schedule_indent: Option<usize> = None;

    let mut current_ecosystem: Option<String> = None;
    let mut current_has_groups = false;
    let mut current_ignores_toolchain = false;
    let mut current_schedule_interval: Option<String> = None;
    let mut current_schedule_has_day = false;

    let mut found_github_actions = false;
    let mut github_actions_has_groups = false;
    let mut github_actions_ignores_toolchain = false;

    for (zero_idx, raw_line) in content.lines().enumerate() {
        let line_no = zero_idx + 1;
        let line = raw_line.trim_end_matches('\r');

        if line
            .chars()
            .take_while(|c| c.is_whitespace())
            .any(|c| c == '\t')
        {
            return Err(format!(
                "tab indentation detected in dependabot.yml at line {line_no}"
            ));
        }

        let indent = line.bytes().take_while(|&b| b == b' ').count();
        let trimmed_start = &line[indent..];
        if trimmed_start.is_empty() || trimmed_start.starts_with('#') {
            continue;
        }

        check_balanced_quotes(line, line_no)?;
        let clean = strip_inline_comment(trimmed_start);
        if clean.is_empty() {
            continue;
        }

        let is_list_item = clean == "-" || clean.starts_with("- ");

        if indent == 0 && !is_list_item {
            if in_schedule_indent.take().is_some() {
                check_dependabot_schedule(
                    current_schedule_interval.as_deref(),
                    current_schedule_has_day,
                )?;
                current_schedule_interval = None;
                current_schedule_has_day = false;
            }
            if current_ecosystem.as_deref() == Some("github-actions") {
                found_github_actions = true;
                github_actions_has_groups |= current_has_groups;
                github_actions_ignores_toolchain |= current_ignores_toolchain;
            }
            current_ecosystem = None;
            current_has_groups = false;
            current_ignores_toolchain = false;
            update_item_indent = None;
            in_ignore_indent = None;
            in_updates = false;

            if let Some((key, val)) = split_key_value(clean) {
                if key == "version" && strip_quotes(val) == "2" {
                    has_version_2 = true;
                } else if key == "updates" {
                    in_updates = true;
                }
            }
            continue;
        }

        if !in_updates {
            continue;
        }

        if is_list_item && update_item_indent.is_none_or(|ui| indent <= ui) {
            if in_schedule_indent.take().is_some() {
                check_dependabot_schedule(
                    current_schedule_interval.as_deref(),
                    current_schedule_has_day,
                )?;
                current_schedule_interval = None;
                current_schedule_has_day = false;
            }
            if current_ecosystem.as_deref() == Some("github-actions") {
                found_github_actions = true;
                github_actions_has_groups |= current_has_groups;
                github_actions_ignores_toolchain |= current_ignores_toolchain;
            }
            current_ecosystem = None;
            current_has_groups = false;
            current_ignores_toolchain = false;
            in_ignore_indent = None;
            update_item_indent = Some(indent);

            if let Some(rest) = clean.strip_prefix("- ") {
                if let Some((key, val)) = split_key_value(rest.trim_start()) {
                    if key == "package-ecosystem" {
                        current_ecosystem = Some(strip_quotes(val).to_string());
                    }
                }
            }
            continue;
        }

        if in_ignore_indent.is_some_and(|ii| indent <= ii) {
            in_ignore_indent = None;
        }
        if in_schedule_indent.is_some_and(|si| indent <= si) {
            check_dependabot_schedule(
                current_schedule_interval.as_deref(),
                current_schedule_has_day,
            )?;
            in_schedule_indent = None;
            current_schedule_interval = None;
            current_schedule_has_day = false;
        }

        let kv_text = clean
            .strip_prefix("- ")
            .map(str::trim_start)
            .unwrap_or(clean);
        let Some((key, val)) = split_key_value(kv_text) else {
            continue;
        };

        if in_ignore_indent.is_some() {
            if key == "dependency-name" && strip_quotes(val) == "dtolnay/rust-toolchain" {
                current_ignores_toolchain = true;
            }
        } else if in_schedule_indent.is_some() {
            match key {
                "interval" => current_schedule_interval = Some(strip_quotes(val).to_string()),
                "day" => current_schedule_has_day = true,
                _ => {}
            }
        } else if update_item_indent.is_some_and(|ui| indent == ui + 2) {
            match key {
                "package-ecosystem" => current_ecosystem = Some(strip_quotes(val).to_string()),
                "ignore" => in_ignore_indent = Some(indent),
                "schedule" => in_schedule_indent = Some(indent),
                "groups" => current_has_groups = true,
                _ => {}
            }
        }
    }

    if in_schedule_indent.is_some() {
        check_dependabot_schedule(
            current_schedule_interval.as_deref(),
            current_schedule_has_day,
        )?;
    }
    if current_ecosystem.as_deref() == Some("github-actions") {
        found_github_actions = true;
        github_actions_has_groups |= current_has_groups;
        github_actions_ignores_toolchain |= current_ignores_toolchain;
    }

    if !has_version_2 {
        return Err("`dependabot.yml` must declare `version: 2`".to_string());
    }
    if !found_github_actions {
        return Err(
            "`dependabot.yml` must configure `package-ecosystem: \"github-actions\"`".to_string(),
        );
    }
    if !github_actions_ignores_toolchain {
        return Err(
            "`dependabot.yml` must ignore `dtolnay/rust-toolchain` under `github-actions` updates"
                .to_string(),
        );
    }
    if !github_actions_has_groups {
        return Err(
            "`dependabot.yml` must define a `groups:` block under `github-actions` updates"
                .to_string(),
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Live Repository Workflow Contract Tests
// ---------------------------------------------------------------------------

const ALL_WORKFLOW_FILES: &[&str] = &[
    "ci.yml",
    "macos-ci.yml",
    "security-verify.yml",
    "release.yml",
    "website.yml",
];

#[test]
fn workflows_structural_sanity() {
    let Some(dir) = workflows_dir() else {
        return;
    };

    for file in ALL_WORKFLOW_FILES {
        let path = dir.join(file);
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        parse_workflow(&content)
            .unwrap_or_else(|e| panic!("structural validation failed for {file}: {e}"));
    }
}

#[test]
fn all_workflows_declare_permissions_and_pin_actions_to_full_sha() {
    let Some(dir) = workflows_dir() else {
        return;
    };

    for file in ALL_WORKFLOW_FILES {
        let path = dir.join(file);
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let wf = parse_workflow(&content).unwrap_or_else(|e| panic!("parse {file}: {e}"));
        validate_workflow_supply_chain(file, &wf)
            .unwrap_or_else(|e| panic!("supply-chain contract failed for {file}: {e}"));
    }
}

#[test]
fn dependabot_config_ignores_rust_toolchain_and_groups_actions() {
    let Some(dir) = github_dir() else {
        return;
    };
    let path = dir.join("dependabot.yml");
    let content = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    validate_dependabot_config(&content).expect("dependabot.yml contract");
}

#[test]
fn security_verify_ci_paths_and_jobs_are_valid() {
    let Some(dir) = workflows_dir() else {
        return;
    };
    let content =
        fs::read_to_string(dir.join("security-verify.yml")).expect("read security-verify.yml");
    let wf = parse_workflow(&content).expect("parse security-verify.yml");
    validate_security_verify_ci(&wf).expect("security-verify.yml contract");
}

#[test]
fn ci_aarch64_cross_runs_qemu_tests() {
    let Some(dir) = workflows_dir() else {
        return;
    };
    let content = fs::read_to_string(dir.join("ci.yml")).expect("read ci.yml");
    let wf = parse_workflow(&content).expect("parse ci.yml");
    validate_aarch64_cross(&wf).expect("aarch64-cross QEMU test contract");
}

#[test]
fn ci_test_job_runs_non_advisory_turbojpeg_clippy_and_tests() {
    let Some(dir) = workflows_dir() else {
        return;
    };
    let content = fs::read_to_string(dir.join("ci.yml")).expect("read ci.yml");
    let wf = parse_workflow(&content).expect("parse ci.yml");
    validate_turbojpeg_in_test_job(&wf).expect("turbojpeg CI contract");
}

#[test]
fn ci_runs_32bit_i686_runtime_tests() {
    let Some(dir) = workflows_dir() else {
        return;
    };
    let content = fs::read_to_string(dir.join("ci.yml")).expect("read ci.yml");
    let wf = parse_workflow(&content).expect("parse ci.yml");
    validate_32bit_runtime_tests(&wf).expect("32-bit i686 runtime test contract");
}

#[test]
fn macos_ci_paths_and_features_are_in_sync() {
    let Some(dir) = workflows_dir() else {
        return;
    };
    let content = fs::read_to_string(dir.join("macos-ci.yml")).expect("read macos-ci.yml");
    let wf = parse_workflow(&content).expect("parse macos-ci.yml");
    validate_macos_ci(&wf).expect("macos-ci contract");
}

// ---------------------------------------------------------------------------
// Negative / Edge-Case Unit Tests for Parser & Policy Validators
// ---------------------------------------------------------------------------

#[test]
fn parser_rejects_tab_indentation_and_malformed_structure() {
    let with_tab = "\
name: Bad
on:
  push:
jobs:
  test:
\truns-on: ubuntu-latest
    steps:
      - run: cargo test
";
    let err = parse_workflow(with_tab).expect_err("tab indentation must fail");
    assert!(err.contains("tab indentation"), "unexpected error: {err}");

    let unbalanced_quote = "\
name: \"Unterminated
on:
  push:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: cargo test
";
    let err = parse_workflow(unbalanced_quote).expect_err("unbalanced quote must fail");
    assert!(err.contains("unbalanced quote"), "unexpected error: {err}");

    let missing_jobs = "\
name: Incomplete
on:
  push:
";
    let err = parse_workflow(missing_jobs).expect_err("missing jobs must fail");
    assert!(err.contains("jobs"), "unexpected error: {err}");
}

#[test]
fn validator_rejects_macos_path_drift_and_missing_neon_paths() {
    let drifted = "\
name: macOS CI
on:
  push:
    paths:
      - \"rustcv/src/simd/neon.rs\"
      - \"rustcv-camera/src/simd/neon.rs\"
      - \"rustcv/src/imgproc/**\"
      - \"rustcv/src/core/**\"
      - \"rustcv-camera/src/decode/**\"
  pull_request:
    paths:
      - \"rustcv/src/simd/neon.rs\"
      - \"rustcv-camera/src/simd/neon.rs\"
      - \"rustcv/src/imgproc/**\"
      - \"rustcv/src/core/**\"
jobs:
  test-macos:
    runs-on: macos-latest
    steps:
      - run: |
          cargo clippy -p rustcv --features parallel,ndarray --all-targets -- -D warnings
          cargo clippy -p rustcv-camera --features parallel --all-targets -- -D warnings
          cargo test -p rustcv --features parallel,ndarray
          cargo test -p rustcv-camera --features parallel
";
    let wf = parse_workflow(drifted).expect("structurally valid YAML");
    let err = validate_macos_ci(&wf).expect_err("path drift must be rejected");
    assert!(err.contains("out of sync"), "unexpected error: {err}");
}

#[test]
fn validator_rejects_continue_on_error_masking_required_jobs_or_steps() {
    let masked_turbojpeg = "\
name: CI
on:
  push:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - name: Install turbojpeg deps
        if: matrix.os == 'ubuntu-latest'
        run: sudo apt-get install -y cmake nasm
      - name: Clippy turbojpeg
        run: |
          cargo clippy -p rustcv-camera --features turbojpeg --all-targets -- -D warnings
          cargo clippy -p rustcv --features turbojpeg,parallel,ndarray --all-targets -- -D warnings
      - name: Run turbojpeg tests
        continue-on-error: true
        run: |
          cargo test -p rustcv-camera --features turbojpeg
          cargo test -p rustcv --features turbojpeg
";
    let wf = parse_workflow(masked_turbojpeg).expect("structurally valid YAML");
    let err = validate_turbojpeg_in_test_job(&wf)
        .expect_err("continue-on-error: true on turbojpeg test step must fail");
    assert!(err.contains("turbojpeg"), "unexpected error: {err}");

    let masked_32bit_job = "\
name: CI
on:
  push:
jobs:
  linux-32bit:
    runs-on: ubuntu-latest
    continue-on-error: true
    steps:
      - run: sudo apt-get install -y gcc-multilib libc6-dev-i386
      - uses: dtolnay/rust-toolchain@stable
        with:
          targets: i686-unknown-linux-gnu
      - run: cargo test -p rustcv --target i686-unknown-linux-gnu
";
    let wf = parse_workflow(masked_32bit_job).expect("structurally valid YAML");
    let err = validate_32bit_runtime_tests(&wf)
        .expect_err("continue-on-error: true on 32-bit job must fail");
    assert!(err.contains("continue-on-error"), "unexpected error: {err}");
}

#[test]
fn validator_rejects_missing_qemu_runner_in_aarch64_cross() {
    let missing_runner = "\
name: CI
on:
  push:
jobs:
  aarch64-cross:
    runs-on: ubuntu-latest
    env:
      CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER: aarch64-linux-gnu-gcc
    steps:
      - run: sudo apt-get install -y gcc-aarch64-linux-gnu qemu-user
      - uses: dtolnay/rust-toolchain@stable
        with:
          targets: aarch64-unknown-linux-gnu
      - run: |
          cargo test -p rustcv --no-default-features --features parallel,ndarray --target aarch64-unknown-linux-gnu
          cargo test -p rustcv-camera --features parallel --target aarch64-unknown-linux-gnu
";
    let wf = parse_workflow(missing_runner).expect("structurally valid YAML");
    let err = validate_aarch64_cross(&wf).expect_err("missing qemu-aarch64 runner must fail");
    assert!(err.contains("qemu-aarch64"), "unexpected error: {err}");
}

#[test]
fn validator_rejects_missing_permissions_and_unpinned_actions() {
    let valid_wf = "\
name: Valid
on:
  push:
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: ./.github/actions/foo
";
    let wf = parse_workflow(valid_wf).expect("structurally valid YAML");
    validate_workflow_supply_chain("valid.yml", &wf)
        .expect("40-char SHA and local action must pass");

    let missing_perms = "\
name: NoPerms
on:
  push:
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
";
    let wf = parse_workflow(missing_perms).expect("structurally valid YAML");
    let err = validate_workflow_supply_chain("no-perms.yml", &wf)
        .expect_err("missing permissions must fail");
    assert!(err.contains("permissions"), "unexpected error: {err}");

    for bad_uses in [
        "actions/checkout@v7",
        "dtolnay/rust-toolchain@nightly",
        "actions/checkout@3d3c42e5aac5ba",
        "actions/checkout@3D3C42E5AAC5BA805825DA76410C181273BA90B1",
        "actions/checkout",
    ] {
        let bad_wf = format!(
            "\
name: BadPin
on:
  push:
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: {bad_uses}
"
        );
        let wf = parse_workflow(&bad_wf).expect("structurally valid YAML");
        validate_workflow_supply_chain("bad-pin.yml", &wf)
            .expect_err(&format!("expected `{bad_uses}` to be rejected"));
    }
}

#[test]
fn validator_rejects_dependabot_missing_toolchain_ignore_or_groups() {
    let missing_ignore = "\
version: 2
updates:
  - package-ecosystem: \"github-actions\"
    directory: \"/\"
    schedule:
      interval: \"monthly\"
    groups:
      github-actions-minor-patch:
        patterns:
          - \"*\"
";
    let err = validate_dependabot_config(missing_ignore)
        .expect_err("missing dtolnay/rust-toolchain ignore must fail");
    assert!(
        err.contains("dtolnay/rust-toolchain"),
        "unexpected error: {err}"
    );

    let missing_groups = "\
version: 2
updates:
  - package-ecosystem: \"github-actions\"
    directory: \"/\"
    schedule:
      interval: \"monthly\"
    ignore:
      - dependency-name: \"dtolnay/rust-toolchain\"
";
    let err = validate_dependabot_config(missing_groups).expect_err("missing groups must fail");
    assert!(err.contains("groups"), "unexpected error: {err}");

    let monthly_with_day = "\
version: 2
updates:
  - package-ecosystem: \"github-actions\"
    directory: \"/\"
    schedule:
      interval: \"monthly\"
      day: \"monday\"
    ignore:
      - dependency-name: \"dtolnay/rust-toolchain\"
    groups:
      github-actions-minor-patch:
        patterns:
          - \"*\"
";
    let err = validate_dependabot_config(monthly_with_day)
        .expect_err("monthly schedule with day must fail");
    assert!(err.contains("monthly"), "unexpected error: {err}");
    assert!(err.contains("day"), "unexpected error: {err}");

    let day_before_monthly = "\
version: 2
updates:
  - package-ecosystem: \"github-actions\"
    directory: \"/\"
    schedule:
      day: \"monday\"
      interval: \"monthly\"
    ignore:
      - dependency-name: \"dtolnay/rust-toolchain\"
    groups:
      github-actions-minor-patch:
        patterns:
          - \"*\"
";
    let err = validate_dependabot_config(day_before_monthly)
        .expect_err("monthly schedule with preceding day must fail");
    assert!(err.contains("monthly"), "unexpected error: {err}");
}
