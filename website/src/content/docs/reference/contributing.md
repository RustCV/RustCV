---
title: Contributing
description: How to build, lint, test, and submit pull requests to RustCV.
---

Contributions of all kinds are welcome—bug reports, platform testing, benchmarks, new `imgproc` algorithms, and documentation improvements!

## Local Verification Commands

Before submitting a pull request, please ensure all checks pass cleanly:

```bash
# Formatting check
cargo fmt --all -- --check

# Compile all workspace targets
cargo check --workspace --all-targets

# Clippy with warnings treated as errors
cargo clippy --workspace --all-targets -- -D warnings

# Hardware-free unit & E2E tests
cargo test --workspace --lib

# Verify wasm32 compatibility
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
```

## Community

- **Issues & PRs**: [github.com/RustCV/RustCV](https://github.com/RustCV/RustCV)
- **Discord**: [Join the RustCV Discord](https://discord.gg/HkskXFgWAE)
