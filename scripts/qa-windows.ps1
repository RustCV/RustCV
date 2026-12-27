# RustCV Guided QA Runner for Windows (MediaFoundation / MSMF)
# Usage: .\scripts\qa-windows.ps1 [-Version v0.4.0] [extra args passed to rustcv-qa]
# Example: .\scripts\qa-windows.ps1 --version v0.4.0
#          .\scripts\qa-windows.ps1 --skip-baseline
#          .\scripts\qa-windows.ps1 --merge

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

Write-Host "=== RustCV Windows (MediaFoundation) Guided QA Launcher ==="
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "cargo not found in PATH. Install Rust via https://rustup.rs first."
    exit 1
}

$rustcVer = (& rustc --version)
Write-Host "Toolchain : $rustcVer"

$hasCmake = [bool](Get-Command cmake -ErrorAction SilentlyContinue)
$hasNasm  = [bool](Get-Command nasm -ErrorAction SilentlyContinue)
if ($hasCmake -and $hasNasm) {
    Write-Host "TurboJPEG : cmake & nasm detected (turbojpeg test will run automatically)"
} else {
    Write-Host "TurboJPEG : cmake/nasm not found (turbojpeg test will be marked SKIP)"
}
Write-Host "Tip       : Ensure Camera access is enabled in Windows Settings -> Privacy & security -> Camera."
Write-Host ""

& cargo run --release --manifest-path "$RepoRoot\tools\qa\Cargo.toml" -- @args
exit $LASTEXITCODE
