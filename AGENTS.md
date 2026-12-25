# Afdec (`XcilGin/afdec`) 开发与发版规范（Project-Wide Always-On）

本仓库为公开开源项目（MIT License），托管 100% 纯 Rust、`#![forbid(unsafe_code)]` 的 Flash/SWF 语义引擎、双核虚拟机（AVM2/AVM1）编译器、声明式矢量与无头渲染器、MCP/JSON-RPC 守护进程及 Afdec Studio 桌面工作台。

## 1. 云端原生开发与自动发版流（无需本机常驻副本）

- **日常开发与测试 → Antigravity 云端 Remote Agents**：
  - 仓库级 `.agents/environment.json` 在新会话创建时会自动执行 `cargo fetch --locked && cargo build --workspace --locked` 预热 13-crate 工作区与 `afdec` 二进制。
  - 修改代码后至少执行 `cargo test --workspace --locked` 验证全绿；若涉及 CLI 或 Studio 改动，附带验证 `./target/debug/afdec --version` 及 `afdec ui --no-open` / `/mcp` 冒烟。
- **持续集成 → `.github/workflows/ci.yml`**：
  - 每次推送或 PR 至 `main` 时自动在 `ubuntu-latest` 运行 `cargo test --workspace --locked`、CLI 冒烟与打包脚本语法检查。
- **跨平台桌面端与 CLI 自动发版 → `.github/workflows/release.yml`**：
  - 推送 `v*` 标签（如 `git tag v0.2.0 && git push origin v0.2.0`）或在 GitHub Actions 手动运行 `workflow_dispatch` 时，自动在免费公开 Runner 上完成全平台构建与验收：
    - `macos-latest`（Apple Silicon `arm64`）：执行 `scripts/package-macos.sh` 生成 `AfdecStudio-macOS-arm64.zip`；
    - `windows-latest`（`x64` + MSVC `/utf-8`）：执行 `scripts/package-windows.ps1` 生成 `AfdecStudio-Windows-x64.zip`；
    - `ubuntu-latest`（Linux `x86_64`）：构建独立单文件 CLI 归档 `afdec-linux-x86_64.tar.gz`；
    - 统一生成 `SHA256SUMS.txt` 并自动发布/更新对应 GitHub Release。
  - 日常迭代与正式发版**无需在 MacBook 本地保留开发副本**；仅当大改 UI 并需重绘 `docs/assets/*.png` 宣传图时，因 `scripts/illustrations/generate_all.py` 依赖 macOS `WKWebView` 截图脚本 `scripts/illustrations/snap_webview.swift`，才需在 macOS 环境执行。

## 2. 架构与依赖铁律（以 `ARCHITECTURE.md` 为唯一基准）

1. **零 `unsafe` 与严格分层 DAG**：全工作区保持 `#![forbid(unsafe_code)]`，遵守 `ARCHITECTURE.md` 第 3 节 13-crate 单向依赖拓扑，禁止跨层回环。
2. **同步确定性内核**：`afdec-core` 至 `afdec-engine` 保持纯同步、无全局可变静态状态、全类型 `Send + Sync`；`tokio` 仅限 `afdec-daemon`、`afdec-studio` 与 `bins/afdec` 外壳层使用。
3. **第三方依赖白名单**：严格遵守 `ARCHITECTURE.md` 第 5 节白名单，禁止引入 `ruffle` 的 `swf` crate、JVM、Flex SDK、Node.js 或 Python 运行时依赖；依赖调整必须同步更新 `Cargo.lock` 并保证 `--locked` 构建通过。
4. **开源仓库卫生**：本仓库为公开仓库，严禁提交任何私有 API Key、个人凭证（`~/.afdec/studio.json`）、含版权的第三方游戏 `.swf` 样本，或 `target/`、`dist/` 构建产物。

## 3. 版本升级同步清单

发布新版本 Tag 前，需同步核对并更新以下 3 处版本号，确保各端产物元数据一致：
1. `Cargo.toml`：`[workspace.package].version`
2. `desktop/macos/Info.plist`：`CFBundleShortVersionString`（及按需递增 `CFBundleVersion`）
3. `desktop/windows/make_ico.py`：`FileVersion` 与 `ProductVersion`

## 4. 提交规范

- 统一使用清晰前缀：`feat:`、`fix:`、`refactor:`、`docs:`、`ci:`、`chore:`。
- 推送或开 PR 前保持工作区干净，先同步 `origin/main` 避免分叉冲突。
