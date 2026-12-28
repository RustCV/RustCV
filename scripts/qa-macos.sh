#!/usr/bin/env bash
# RustCV Guided QA Runner for macOS (AVFoundation)
# Usage: ./scripts/qa-macos.sh [--version v0.5.0] [--skip-baseline] [--merge]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== RustCV macOS (AVFoundation) Guided QA Launcher ==="
command -v cargo >/dev/null 2>&1 || { echo "Error: cargo not found in PATH."; exit 1; }
echo "Toolchain : $(rustc --version)"
echo "Tip       : Ensure your terminal app has Camera permission in System Settings -> Privacy & Security -> Camera."
echo ""

exec cargo run --release --manifest-path "$REPO_ROOT/tools/qa/Cargo.toml" -- "$@"
