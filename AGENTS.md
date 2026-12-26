# Afdec (`XcilGin/afdec`) 开发与发版规范（Project-Wide Always-On）

本仓库为公开开源项目（MIT License），托管 100% 纯 Rust、`#![forbid(unsafe_code)]` 的 Flash/SWF 语义引擎、双核虚拟机（AVM2/AVM1）编译器、声明式矢量与无头渲染器、MCP/JSON-RPC 守护进程及 Afdec Studio 桌面工作台。

## 1. 三端分工与随手开窗分流

- **Mac 端（macOS 本地）→ 日常开发、测试与 Studio 调试主力**：
  - 在 Mac 本地保留工作副本直接开发与验证，改完至少跑 `cargo test --workspace --locked`；涉及 CLI 或 Studio 改动附验 `./target/debug/afdec --version` 及 `afdec ui --no-open` / `/mcp` 冒烟；重绘 `docs/assets/*.png` 宣传图（`scripts/illustrations/generate_all.py` + `snap_webview.swift`）亦在 Mac 完成。
  - 收到 `[HANDOFF -> MAC]` 接力卡时先 `git pull --rebase origin main`，随后直接推进。
- **RemoteGitHub 端（云端容器，对话较慢）→ 极薄兜底**：
  - 仅直接处理极轻量任务（问答、定位、≤2 处文档/配置小改、查/触发 CI、合 PR）或无人值守任务；中大型 Rust 开发/重构仅做 1 轮只读预研并输出 `[HANDOFF -> MAC]` 接力卡（含 `仓库/基准`、`任务目标`、`现场/定位`、`实施要点`、`验收与上线`），末尾附：「如你此刻不在 Mac 旁，回复『云端直接做』我立刻在此推进。」
  - `.agents/environment.json` 为加速冷启动不再开机全量编译；云端确需验证时再按需执行 `cargo check/test --workspace --locked`。
- **XcilCloud 端（953 MiB RAM）→ 严禁开发与 Rust 编译**：
  - 绝不在 `XcilCloud` 执行任何 `cargo` 构建或测试；随手在该端发起本仓任务时直接熔断并输出 `[HANDOFF -> MAC]` 接力卡。

## 2. CI 与跨平台自动发版流

- **持续集成（`.github/workflows/ci.yml`）**：推送或 PR 至 `main` 时在 `ubuntu-latest` 自动运行 `cargo test --workspace --locked`、CLI 冒烟与打包脚本语法检查。
- **跨平台自动发版（`.github/workflows/release.yml`）**：Mac 推送 `v*` 标签（如 `git tag v0.2.0 && git push origin v0.2.0`）或在 Actions 手动 `workflow_dispatch` 时，免费 Runner 自动产出并发布至 GitHub Release：
  - `macos-latest`（`arm64`）：`scripts/package-macos.sh` → `AfdecStudio-macOS-arm64.zip`
  - `windows-latest`（`x64` + MSVC `/utf-8`）：`scripts/package-windows.ps1` → `AfdecStudio-Windows-x64.zip`
  - `ubuntu-latest`（`x86_64`）：独立 CLI 归档 `afdec-linux-x86_64.tar.gz`
  - 自动生成 `SHA256SUMS.txt` 并上传/更新对应 Release。

## 3. 架构与依赖铁律（以 `ARCHITECTURE.md` 为唯一基准）

1. **零 `unsafe` 与严格分层 DAG**：全工作区保持 `#![forbid(unsafe_code)]`，遵守 `ARCHITECTURE.md` 第 3 节 13-crate 单向依赖拓扑，禁止跨层回环。
2. **同步确定性内核**：`afdec-core` 至 `afdec-engine` 保持纯同步、无全局可变静态状态、全类型 `Send + Sync`；`tokio` 仅限 `afdec-daemon`、`afdec-studio` 与 `bins/afdec` 外壳层使用。
3. **第三方依赖白名单**：严格遵守 `ARCHITECTURE.md` 第 5 节白名单，禁止引入 `ruffle` 的 `swf` crate、JVM、Flex SDK、Node.js 或 Python 运行时依赖；依赖调整必须同步更新 `Cargo.lock` 并保证 `--locked` 构建通过。
4. **开源仓库卫生**：公开仓库严禁提交私有 API Key、个人凭证（`~/.afdec/studio.json`）、含版权第三方 `.swf` 样本，或 `target/`、`dist/` 构建产物。

## 4. 版本升级同步清单与提交规范

- 发布新版本 Tag 前同步更新 3 处版本号：`Cargo.toml`（`[workspace.package].version`）、`desktop/macos/Info.plist`（`CFBundleShortVersionString`，按需递增 `CFBundleVersion`）、`desktop/windows/make_ico.py`（`FileVersion` 与 `ProductVersion`）。
- 提交前缀统一使用 `feat:`、`fix:`、`refactor:`、`docs:`、`ci:`、`chore:`；推送或开 PR 前先同步 `origin/main` 并保持工作区干净。
