---
title: Contributing
description: How to build, lint, test, and submit pull requests to RustCV.
---

Contributions of all kinds are welcome—bug reports, platform testing, benchmarks, new `imgproc` algorithms, and documentation improvements!

## Local Verification Commands

Before submitting a pull request, please ensure all checks pass cleanly (MSRV: **Rust 1.88**):

```bash
# Formatting check
cargo fmt --all -- --check

# Compile all workspace targets
cargo check --workspace --all-targets

# Clippy with warnings treated as errors
cargo clippy --workspace --all-targets -- -D warnings

# Hardware-free unit, integration, and zero-alloc CountingAllocator tests
cargo test --workspace

# Verify wasm32 compatibility
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features

# Optional: Criterion imgproc benchmarks & supply-chain audit (deny.toml)
cargo bench -p rustcv --bench imgproc
cargo deny check
```

## Security & Community

- **Security Policy**: See [`SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md) for vulnerability reporting and supported versions.
- **Issues & PRs**: [github.com/RustCV/RustCV](https://github.com/RustCV/RustCV)
- **Discord**: [Join the RustCV Discord](https://discord.gg/HkskXFgWAE)
