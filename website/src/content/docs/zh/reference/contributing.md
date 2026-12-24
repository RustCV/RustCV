---
title: 参与贡献
description: 本地构建、代码规范检查、测试命令与 PR 提交流程。
---

欢迎任何形式的贡献——无论是反馈 Bug、跨平台实机验证、新增 `imgproc` 算法还是完善文档！

## 提交前本地校验

```bash
# 格式检查
cargo fmt --all -- --check

# 全工作空间编译检查
cargo check --workspace --all-targets

# Clippy 零警告检查
cargo clippy --workspace --all-targets -- -D warnings

# 无硬件单元测试与端到端测试
cargo test --workspace --lib

# 验证 wasm32 编译兼容性
cargo check -p rustcv --target wasm32-unknown-unknown --no-default-features
```

## 社区入口

- **GitHub 仓库**：[github.com/RustCV/RustCV](https://github.com/RustCV/RustCV)
- **Discord 社区**：[加入 RustCV Discord](https://discord.gg/HkskXFgWAE)
