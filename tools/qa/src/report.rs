//! Public Markdown & machine-readable JSON report generation plus cross-platform summary merging.

use crate::env::EnvInfo;
use std::fs;
use std::path::Path;

/// Outcome of a single automated or interactive check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Fail,
    Skip,
}

impl CheckStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skip => "SKIP",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skip => "SKIP",
        }
    }
}

/// One recorded test case inside the QA report.
#[derive(Debug, Clone)]
pub struct CheckResult {
    pub stage: String,
    pub name: String,
    pub command: String,
    pub status: CheckStatus,
    pub duration_secs: f64,
    pub summary: String,
    pub log_excerpt: String,
}

/// Sanitized summary of a physical camera discovered during Stage 2.
#[derive(Debug, Clone)]
pub struct DeviceSummary {
    pub index: u32,
    pub name: String,
    pub bus_info: String,
    pub mode_count: usize,
    pub role: String,
}

/// Complete per-machine QA report.
#[derive(Debug, Clone)]
pub struct QaReport {
    pub env: EnvInfo,
    pub permission_status: String,
    pub devices: Vec<DeviceSummary>,
    pub checks: Vec<CheckResult>,
    pub total_duration_secs: f64,
}

impl QaReport {
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut pass = 0;
        let mut fail = 0;
        let mut skip = 0;
        for c in &self.checks {
            match c.status {
                CheckStatus::Pass => pass += 1,
                CheckStatus::Fail => fail += 1,
                CheckStatus::Skip => skip += 1,
            }
        }
        (pass, fail, skip)
    }

    pub fn verdict(&self) -> &'static str {
        let (_, fail, _) = self.counts();
        if fail == 0 {
            "PASS"
        } else {
            "FAIL"
        }
    }

    /// Render a clean, publication-ready Markdown report suitable for GitHub and release notes.
    pub fn to_markdown(&self) -> String {
        let (pass, fail, skip) = self.counts();
        let mut md = String::with_capacity(8192);

        md.push_str(&format!(
            "# RustCV `{}` Hardware & QA Verification Report — `{}`\n\n",
            self.env.release_version, self.env.platform_slug
        ));

        let badge_color = if fail == 0 { "brightgreen" } else { "red" };
        md.push_str(&format!(
            "![Verdict](https://img.shields.io/badge/verdict-{}-{badge_color}) \
             ![Passed](https://img.shields.io/badge/passed-{pass}-brightgreen) \
             ![Failed](https://img.shields.io/badge/failed-{fail}-{}) \
             ![Skipped](https://img.shields.io/badge/skipped-{skip}-lightgrey)\n\n",
            self.verdict(),
            if fail == 0 { "lightgrey" } else { "red" }
        ));

        md.push_str("## 1. Environment Fingerprint\n\n");
        md.push_str("| Property | Value |\n| :--- | :--- |\n");
        md.push_str(&format!("| **Release** | `{}` |\n", self.env.release_version));
        md.push_str(&format!(
            "| **Git Commit** | `{}`{} |\n",
            self.env.git_commit,
            if self.env.git_dirty { " (dirty working tree)" } else { " (clean)" }
        ));
        md.push_str(&format!("| **Operating System** | {} |\n", escape_md(&self.env.os_pretty)));
        md.push_str(&format!("| **Architecture / CPU** | `{}` — {} |\n", self.env.arch, escape_md(&self.env.cpu)));
        md.push_str(&format!(
            "| **SIMD Backend / Threads** | `{}` ({} logical CPUs) |\n",
            escape_md(&self.env.simd_backend),
            self.env.logical_cpus
        ));
        md.push_str(&format!("| **Rust Toolchain** | `{}` |\n", escape_md(&self.env.rustc_version)));
        md.push_str(&format!("| **Camera Permission** | `{}` |\n", escape_md(&self.permission_status)));
        md.push_str(&format!("| **Run Timestamp** | {} |\n", self.env.timestamp_utc));
        md.push_str(&format!("| **Total Duration** | {:.1}s |\n\n", self.total_duration_secs));

        md.push_str("## 2. Discovered Camera Hardware\n\n");
        if self.devices.is_empty() {
            md.push_str("_No physical capture-capable cameras were detected on this machine._\n\n");
        } else {
            md.push_str("| Index | Name | Bus Info | Modes | QA Role |\n| :---: | :--- | :--- | :---: | :--- |\n");
            for d in &self.devices {
                md.push_str(&format!(
                    "| {} | {} | `{}` | {} | {} |\n",
                    d.index,
                    escape_md(&d.name),
                    escape_md(&d.bus_info),
                    d.mode_count,
                    escape_md(&d.role)
                ));
            }
            md.push('\n');
        }

        md.push_str("## 3. Verification Results\n\n");
        md.push_str("| Stage | Check | Status | Duration | Summary |\n| :--- | :--- | :---: | :---: | :--- |\n");
        for c in &self.checks {
            let icon = match c.status {
                CheckStatus::Pass => "PASS",
                CheckStatus::Fail => "FAIL",
                CheckStatus::Skip => "SKIP",
            };
            md.push_str(&format!(
                "| {} | **{}** | `{}` | {:.1}s | {} |\n",
                escape_md(&c.stage),
                escape_md(&c.name),
                icon,
                c.duration_secs,
                escape_md(&c.summary)
            ));
        }
        md.push('\n');

        let detailed: Vec<&CheckResult> = self
            .checks
            .iter()
            .filter(|c| !c.log_excerpt.trim().is_empty())
            .collect();
        if !detailed.is_empty() {
            md.push_str("## 4. Captured Command Logs & Telemetry\n\n");
            for c in detailed {
                md.push_str(&format!(
                    "<details>\n<summary>[{}] {} — {} ({:.1}s)</summary>\n\n",
                    c.status.badge(),
                    escape_md(&c.stage),
                    escape_md(&c.name),
                    c.duration_secs
                ));
                if !c.command.is_empty() {
                    md.push_str(&format!("Command: `{}`\n\n", c.command));
                }
                md.push_str("```text\n");
                md.push_str(c.log_excerpt.trim_end());
                md.push_str("\n```\n\n</details>\n\n");
            }
        }

        md.push_str("---\n\n_Generated by `rustcv-qa` (`tools/qa`) — sanitized for public release._\n");
        md
    }

    /// Serialize report to a simple, self-contained JSON format for cross-platform merging.
    pub fn to_json(&self) -> String {
        let (pass, fail, skip) = self.counts();
        let mut s = String::with_capacity(4096);
        s.push_str("{\n");
        s.push_str(&format!("  \"release_version\": {},\n", json_str(&self.env.release_version)));
        s.push_str(&format!("  \"platform_slug\": {},\n", json_str(&self.env.platform_slug)));
        s.push_str(&format!("  \"os_pretty\": {},\n", json_str(&self.env.os_pretty)));
        s.push_str(&format!("  \"arch\": {},\n", json_str(&self.env.arch)));
        s.push_str(&format!("  \"cpu\": {},\n", json_str(&self.env.cpu)));
        s.push_str(&format!("  \"simd_backend\": {},\n", json_str(&self.env.simd_backend)));
        s.push_str(&format!("  \"logical_cpus\": {},\n", self.env.logical_cpus));
        s.push_str(&format!("  \"rustc_version\": {},\n", json_str(&self.env.rustc_version)));
        s.push_str(&format!("  \"git_commit\": {},\n", json_str(&self.env.git_commit)));
        s.push_str(&format!("  \"timestamp_utc\": {},\n", json_str(&self.env.timestamp_utc)));
        s.push_str(&format!("  \"permission_status\": {},\n", json_str(&self.permission_status)));
        s.push_str(&format!("  \"verdict\": {},\n", json_str(self.verdict())));
        s.push_str(&format!("  \"passed\": {pass},\n"));
        s.push_str(&format!("  \"failed\": {fail},\n"));
        s.push_str(&format!("  \"skipped\": {skip},\n"));
        s.push_str(&format!("  \"total_duration_secs\": {:.2},\n", self.total_duration_secs));

        s.push_str("  \"devices\": [\n");
        for (i, d) in self.devices.iter().enumerate() {
            let comma = if i + 1 < self.devices.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"name\": {}, \"bus_info\": {}, \"modes\": {}, \"role\": {}}}{comma}\n",
                json_str(&d.name),
                json_str(&d.bus_info),
                d.mode_count,
                json_str(&d.role)
            ));
        }
        s.push_str("  ],\n");

        s.push_str("  \"checks\": [\n");
        for (i, c) in self.checks.iter().enumerate() {
            let comma = if i + 1 < self.checks.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"stage\": {}, \"name\": {}, \"status\": {}, \"duration_secs\": {:.2}, \"summary\": {}}}{comma}\n",
                json_str(&c.stage),
                json_str(&c.name),
                json_str(c.status.as_str()),
                c.duration_secs,
                json_str(&c.summary)
            ));
        }
        s.push_str("  ]\n");
        s.push_str("}\n");
        s
    }
}

/// Merge all `*.json` platform reports in `dir` into a single public `SUMMARY.md`.
pub fn merge_reports_in_dir(dir: &Path) -> Result<String, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    let mut parsed: Vec<ParsedSummary> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let content = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        parsed.push(parse_summary_json(&content, &path));
    }

    if parsed.is_empty() {
        return Err(format!("no *.json report files found in {}", dir.display()));
    }
    parsed.sort_by(|a, b| a.platform_slug.cmp(&b.platform_slug));

    let release = parsed[0].release_version.clone();
    let mut md = String::with_capacity(4096);
    md.push_str(&format!(
        "# RustCV `{release}` Cross-Platform Hardware Verification Summary\n\n"
    ));
    md.push_str("This matrix aggregates real-machine QA reports generated by `rustcv-qa` across desktop operating systems.\n\n");

    md.push_str("## Platform Overview\n\n");
    md.push_str("| Platform | OS | SIMD | Git Commit | Verdict | Passed | Failed | Skipped | Detailed Report |\n");
    md.push_str("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n");
    for p in &parsed {
        md.push_str(&format!(
            "| `{}` | {} | `{}` | `{}` | `{}` | {} | {} | {} | [`{}.md`](./{}.md) |\n",
            p.platform_slug,
            escape_md(&p.os_pretty),
            escape_md(&p.simd_backend),
            p.git_commit,
            p.verdict,
            p.passed,
            p.failed,
            p.skipped,
            p.platform_slug,
            p.platform_slug
        ));
    }
    md.push('\n');

    // Collect union of all check names in stable order.
    let mut check_names: Vec<String> = Vec::new();
    for p in &parsed {
        for (name, _) in &p.checks {
            if !check_names.contains(name) {
                check_names.push(name.clone());
            }
        }
    }

    md.push_str("## Check Matrix\n\n");
    md.push_str("| Check |");
    for p in &parsed {
        md.push_str(&format!(" `{}` |", p.platform_slug));
    }
    md.push('\n');
    md.push_str("| :--- |");
    for _ in &parsed {
        md.push_str(" :---: |");
    }
    md.push('\n');

    for name in &check_names {
        md.push_str(&format!("| {} |", escape_md(name)));
        for p in &parsed {
            let cell = p
                .checks
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, st)| format!("`{st}`"))
                .unwrap_or_else(|| "—".to_string());
            md.push_str(&format!(" {cell} |"));
        }
        md.push('\n');
    }

    md.push_str("\n---\n\n_Aggregated by `rustcv-qa --merge`._\n");
    Ok(md)
}

struct ParsedSummary {
    release_version: String,
    platform_slug: String,
    os_pretty: String,
    simd_backend: String,
    git_commit: String,
    verdict: String,
    passed: String,
    failed: String,
    skipped: String,
    checks: Vec<(String, String)>,
}

fn parse_summary_json(content: &str, path: &Path) -> ParsedSummary {
    let fallback_slug = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let mut checks = Vec::new();
    let mut in_checks = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("\"checks\":") {
            in_checks = true;
            continue;
        }
        if in_checks {
            if trimmed.starts_with(']') {
                in_checks = false;
                continue;
            }
            if let (Some(name), Some(status)) = (
                extract_json_field(trimmed, "name"),
                extract_json_field(trimmed, "status"),
            ) {
                checks.push((name, status));
            }
        }
    }

    ParsedSummary {
        release_version: extract_json_field(content, "release_version")
            .unwrap_or_else(|| "v0.5.0".to_string()),
        platform_slug: extract_json_field(content, "platform_slug").unwrap_or(fallback_slug),
        os_pretty: extract_json_field(content, "os_pretty").unwrap_or_else(|| "unknown".to_string()),
        simd_backend: extract_json_field(content, "simd_backend")
            .unwrap_or_else(|| "n/a".to_string()),
        git_commit: extract_json_field(content, "git_commit").unwrap_or_else(|| "unknown".to_string()),
        verdict: extract_json_field(content, "verdict").unwrap_or_else(|| "UNKNOWN".to_string()),
        passed: extract_json_number(content, "passed").unwrap_or_else(|| "0".to_string()),
        failed: extract_json_number(content, "failed").unwrap_or_else(|| "0".to_string()),
        skipped: extract_json_number(content, "skipped").unwrap_or_else(|| "0".to_string()),
        checks,
    }
}

fn extract_json_field(text: &str, key: &str) -> Option<String> {
    fn parse_hex4(chars: &mut std::str::Chars<'_>) -> Option<u16> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let digit = chars.next()?.to_digit(16)? as u16;
            val = (val << 4) | digit;
        }
        Some(val)
    }

    let needle = format!("\"{key}\": \"");
    let start = text.find(&needle)? + needle.len();
    let mut chars = text[start..].chars();
    let mut out = String::new();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let code = parse_hex4(&mut chars)?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if chars.next()? != '\\' || chars.next()? != 'u' {
                            return None;
                        }
                        let low = parse_hex4(&mut chars)?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return None;
                        }
                        let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                        out.push(char::from_u32(cp)?);
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        return None;
                    } else {
                        out.push(char::from_u32(code as u32)?);
                    }
                }
                other => out.push(other),
            }
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_number(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\": ");
    let start = text.find(&needle)? + needle.len();
    let rest = &text[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn escape_md(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_markdown_and_json_preserve_simd_backend_and_merge_cleanly() {
        let env = EnvInfo {
            os_pretty: "macOS 26.5".to_string(),
            arch: "aarch64".to_string(),
            cpu: "Apple M4".to_string(),
            simd_backend: "neon".to_string(),
            logical_cpus: 10,
            rustc_version: "rustc 1.99.0".to_string(),
            git_commit: "abc1234".to_string(),
            git_dirty: false,
            release_version: "v0.5.0".to_string(),
            timestamp_utc: "2026-12-28 00:00:00 UTC".to_string(),
            platform_slug: "macos-aarch64".to_string(),
        };
        let report = QaReport {
            env,
            permission_status: "Granted".to_string(),
            devices: vec![],
            checks: vec![CheckResult {
                stage: "Stage 1".to_string(),
                name: "SIMD parity".to_string(),
                command: "cargo test -p rustcv --test simd_parity".to_string(),
                status: CheckStatus::Pass,
                duration_secs: 0.4,
                summary: "ok".to_string(),
                log_excerpt: String::new(),
            }],
            total_duration_secs: 0.4,
        };

        let md = report.to_markdown();
        assert!(md.contains("| **SIMD Backend / Threads** | `neon` (10 logical CPUs) |"));
        let json = report.to_json();
        assert!(json.contains("\"simd_backend\": \"neon\""));
        assert!(json.contains("\"logical_cpus\": 10"));

        let parsed = parse_summary_json(&json, Path::new("macos-aarch64.json"));
        assert_eq!(parsed.release_version, "v0.5.0");
        assert_eq!(parsed.simd_backend, "neon");
        assert_eq!(parsed.checks, vec![("SIMD parity".to_string(), "PASS".to_string())]);
    }

    #[test]
    fn extract_json_field_preserves_utf8_escapes_and_rejects_malformed_inputs() {
        let zh_sample = "摄像头 1280×720 — 测试 (45° / 120µs)";
        let jp_sample = "カメラテスト";
        let emoji_sample = "📷🔍🚀";

        // Direct extraction with UTF-8, standard escapes, BMP \uXXXX, and surrogate pairs.
        let raw_json = format!(
            "{{\n  \"utf8\": \"{zh_sample} | {jp_sample} | {emoji_sample}\",\n  \"escapes\": \"line1\\nline2\\r\\n\\t\\\"quoted\\\"\\\\slash\",\n  \"unicode\": \"120\\u00B5s \\uD83D\\uDCF7\"\n}}"
        );
        assert_eq!(
            extract_json_field(&raw_json, "utf8").as_deref(),
            Some("摄像头 1280×720 — 测试 (45° / 120µs) | カメラテスト | 📷🔍🚀")
        );
        assert_eq!(
            extract_json_field(&raw_json, "escapes").as_deref(),
            Some("line1\nline2\r\n\t\"quoted\"\\slash")
        );
        assert_eq!(
            extract_json_field(&raw_json, "unicode").as_deref(),
            Some("120µs 📷")
        );

        // Edge failures must return None cleanly.
        assert_eq!(extract_json_field(&raw_json, "missing_key"), None);
        assert_eq!(extract_json_field("{\"k\": \"unterminated", "k"), None);
        assert_eq!(extract_json_field("{\"k\": \"trailing\\", "k"), None);
        assert_eq!(extract_json_field("{\"k\": \"trunc\\u12\"", "k"), None);
        assert_eq!(extract_json_field("{\"k\": \"bad\\uZZZZ\"", "k"), None);

        // Full QaReport::to_json() -> parse_summary_json() -> merge_reports_in_dir() round-trip.
        let env = EnvInfo {
            os_pretty: format!("macOS — {zh_sample}"),
            arch: "aarch64".to_string(),
            cpu: format!("Apple M4 {emoji_sample}"),
            simd_backend: jp_sample.to_string(),
            logical_cpus: 10,
            rustc_version: "rustc 1.99.0".to_string(),
            git_commit: "abc1234".to_string(),
            git_dirty: false,
            release_version: "v0.5.0".to_string(),
            timestamp_utc: "2026-12-28 00:00:00 UTC".to_string(),
            platform_slug: "macos-utf8".to_string(),
        };
        let report = QaReport {
            env,
            permission_status: "Granted".to_string(),
            devices: vec![DeviceSummary {
                index: 0,
                name: zh_sample.to_string(),
                bus_info: "usb-0".to_string(),
                mode_count: 2,
                role: jp_sample.to_string(),
            }],
            checks: vec![CheckResult {
                stage: "Stage 1".to_string(),
                name: format!("{emoji_sample} {zh_sample}"),
                command: "cargo test".to_string(),
                status: CheckStatus::Pass,
                duration_secs: 0.25,
                summary: format!("{jp_sample}\r\n{zh_sample}"),
                log_excerpt: String::new(),
            }],
            total_duration_secs: 0.25,
        };

        let json = report.to_json();
        assert_eq!(
            extract_json_field(&json, "cpu").as_deref(),
            Some("Apple M4 📷🔍🚀")
        );

        let parsed = parse_summary_json(&json, Path::new("macos-utf8.json"));
        assert_eq!(parsed.os_pretty, format!("macOS — {zh_sample}"));
        assert_eq!(parsed.simd_backend, jp_sample);
        assert_eq!(
            parsed.checks,
            vec![(format!("{emoji_sample} {zh_sample}"), "PASS".to_string())]
        );

        let temp_dir =
            std::env::temp_dir().join(format!("rustcv_qa_utf8_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).expect("create temp qa report dir");
        fs::write(temp_dir.join("macos-utf8.json"), &json).expect("write temp report json");
        let summary_md = merge_reports_in_dir(&temp_dir).expect("merge utf8 json report");
        let _ = fs::remove_dir_all(&temp_dir);

        assert!(summary_md.contains(zh_sample));
        assert!(summary_md.contains(jp_sample));
        assert!(summary_md.contains(emoji_sample));
    }

    #[test]
    fn production_standards_reflects_v050_baseline() {
        let doc_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/PRODUCTION_STANDARDS.md");
        if !doc_path.exists() {
            return;
        }
        let content = fs::read_to_string(&doc_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", doc_path.display()));

        assert!(
            content.contains("v0.5.0 Baseline") || content.contains("`v0.5.0` Baseline"),
            "Status Legend should reflect v0.5.0 Baseline"
        );
        assert!(
            !content.contains("v0.4.0 Baseline") && !content.contains("`v0.4.0` Baseline"),
            "Status Legend must not remain at stale v0.4.0 Baseline"
        );

        let status_cell = |row_num: usize| -> String {
            let prefix = format!("| {row_num} |");
            let line = content
                .lines()
                .find(|l| l.trim_start().starts_with(&prefix))
                .unwrap_or_else(|| panic!("missing row {row_num} in PRODUCTION_STANDARDS.md"));
            let cols: Vec<&str> = line.split('|').collect();
            assert!(
                cols.len() >= 6,
                "unexpected table format on row {row_num}: {line}"
            );
            cols[5].trim().to_string()
        };

        let assert_shipped_v05 = |row_num: usize, expected_keywords: &[&str]| {
            let status = status_cell(row_num);
            assert!(
                !status.contains("Planned"),
                "row {row_num} status must not be stale `Planned`: {status}"
            );
            assert!(
                status.contains("`Done`") || status.contains("`In Progress`"),
                "row {row_num} status must be `Done` or `In Progress`: {status}"
            );
            assert!(
                status.contains("v0.5"),
                "row {row_num} status must note v0.5 progress: {status}"
            );
            let status_lower = status.to_ascii_lowercase();
            for kw in expected_keywords {
                assert!(
                    status_lower.contains(&kw.to_ascii_lowercase()),
                    "row {row_num} status missing `{kw}`: {status}"
                );
            }
        };

        assert_shipped_v05(1, &["i16", "f16", "hwc", "chw"]);
        assert_shipped_v05(2, &["MatPool", "AlignedBuf"]);
        assert_shipped_v05(3, &["DLPack", "v1.0"]);
        assert_shipped_v05(6, &[]);
        assert_shipped_v05(17, &["pyr_down", "pyr_up"]);
        assert_shipped_v05(24, &["ParallelConfig", "ParallelPool"]);
        assert_shipped_v05(37, &["simd128"]);
    }
}
