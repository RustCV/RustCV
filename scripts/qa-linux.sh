#!/usr/bin/env bash
# RustCV Guided QA Runner for Linux (V4L2)
# Usage: ./scripts/qa-linux.sh [--version v0.5.0] [--skip-baseline] [--merge]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== RustCV Linux (V4L2) Guided QA Launcher ==="
command -v cargo >/dev/null 2>&1 || { echo "Error: cargo not found in PATH."; exit 1; }
echo "Toolchain : $(rustc --version)"
echo "Tip       : To include the virtual V4L2 driver test, run 'sudo modprobe vivid n_devs=1' before starting."
echo ""

exec cargo run --release --manifest-path "$REPO_ROOT/tools/qa/Cargo.toml" -- "$@"
