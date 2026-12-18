#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
PKG_NAME="AfdecStudio-Windows-x64"
PKG_DIR="$DIST_DIR/$PKG_NAME"
ZIP_PATH="$DIST_DIR/$PKG_NAME.zip"
WRAP_DIR="$ROOT_DIR/target/win-cross-toolchain"

# 1. Locate zig binary for zero-install Windows x86_64 cross-compilation
ZIG_BIN="${AFDEC_ZIG_BIN:-}"
if [[ -z "$ZIG_BIN" ]]; then
  if command -v zig >/dev/null 2>&1; then
    ZIG_BIN="$(command -v zig)"
  fi
fi

if [[ -z "$ZIG_BIN" || ! -x "$ZIG_BIN" ]]; then
  echo "error: zig compiler not found. Set AFDEC_ZIG_BIN=/path/to/zig or install zig." >&2
  exit 1
fi

if ! rustup target list --installed | grep -qx "x86_64-pc-windows-gnu"; then
  echo "[0/5] Installing Rust target x86_64-pc-windows-gnu..."
  rustup target add x86_64-pc-windows-gnu
fi

echo "[1/5] Preparing self-contained zig mingw-w64 cross-toolchain wrapper..."
mkdir -p "$WRAP_DIR"

cat > "$WRAP_DIR/synchronization.def" <<'EOF'
LIBRARY api-ms-win-core-synch-l1-2-0.dll
EXPORTS
WaitOnAddress
WakeByAddressAll
WakeByAddressSingle
EOF

"$ZIG_BIN" dlltool -m i386:x86-64 -d "$WRAP_DIR/synchronization.def" -l "$WRAP_DIR/libsynchronization.a"

cat > "$WRAP_DIR/x86_64-w64-mingw32-ar" <<'EOF'
#!/usr/bin/env bash
exec "$AFDEC_ZIG_BIN" ar "$@"
EOF
cat > "$WRAP_DIR/x86_64-w64-mingw32-ranlib" <<'EOF'
#!/usr/bin/env bash
exec "$AFDEC_ZIG_BIN" ranlib "$@"
EOF
cat > "$WRAP_DIR/x86_64-w64-mingw32-dlltool" <<'EOF'
#!/usr/bin/env bash
exec "$AFDEC_ZIG_BIN" dlltool "$@"
EOF

cat > "$WRAP_DIR/x86_64-w64-mingw32-gcc" <<'PY'
#!/usr/bin/env python3
import os, shutil, subprocess, sys

ZIG = os.environ["AFDEC_ZIG_BIN"]
WRAP_DIR = os.path.dirname(os.path.abspath(__file__))

def expand_args(raw_args):
    out = []
    for a in raw_args:
        if a.startswith("@") and os.path.isfile(a[1:]):
            with open(a[1:], "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
                        s = s[1:-1].replace('\\"', '"').replace('\\\\', '\\')
                    if s:
                        out.append(s)
        else:
            out.append(a)
    return out

def patch_compiler_builtins(src_rlib):
    dst = os.path.join(WRAP_DIR, os.path.basename(src_rlib))
    if os.path.isfile(dst) and os.path.getmtime(dst) >= os.path.getmtime(src_rlib):
        return dst
    shutil.copy2(src_rlib, dst)
    data = open(src_rlib, "rb").read()
    dead = []
    if data.startswith(b"!<arch>\n"):
        pos = 8
        ext_names = b""
        while pos + 60 <= len(data):
            hdr = data[pos:pos + 60]
            raw_name = hdr[0:16].decode("latin1").strip()
            size = int(hdr[48:58].decode("latin1").strip() or "0")
            body = data[pos + 60:pos + 60 + size]
            pos += 60 + size + (size & 1)
            if raw_name == "//":
                ext_names = body
                continue
            if raw_name in ("/", "/SYM64/"):
                continue
            if raw_name.startswith("/") and raw_name[1:].isdigit():
                off = int(raw_name[1:])
                end = ext_names.find(b"/\n", off)
                if end < 0:
                    end = ext_names.find(b"\n", off)
                name = ext_names[off:end].decode("latin1").rstrip("/")
            else:
                name = raw_name.rstrip("/")
            if name.endswith(".o") and b"___chkstk_ms" in body:
                dead.append(name)
    if dead:
        subprocess.check_call([ZIG, "ar", "d", dst] + dead)
        subprocess.check_call([ZIG, "ranlib", dst])
    return dst

filtered = ["-L", WRAP_DIR]
args = expand_args(sys.argv[1:])
i = 0
while i < len(args):
    a = args[i]
    i += 1
    if a.startswith("--target="):
        continue
    if a in ("-target", "--target") and i < len(args):
        i += 1
        continue
    norm = a.replace("\\", "/")
    base = os.path.basename(norm)
    if base.startswith("libcompiler_builtins-") and base.endswith(".rlib") and os.path.isfile(a):
        filtered.append(patch_compiler_builtins(a))
        continue
    if norm.endswith("/self-contained/crt2.o") or norm.endswith("/self-contained/dllcrt2.o"):
        continue
    if a == "-lgcc_eh":
        filtered.append("-lunwind")
        continue
    if a in (
        "-Wl,--large-address-aware",
        "-Wl,--disable-auto-image-base",
        "-Wl,-Bstatic",
        "-Wl,-Bdynamic",
        "-Wl,-O1",
        "-nodefaultlibs",
        "-lgcc",
        "-lmsvcrt",
        "-lmingwex",
        "-lmingw32",
        "-l:libpthread.a",
    ):
        continue
    filtered.append(a)

extra = ["-Wl,-s"] if "-c" not in args else []
os.execv(
    ZIG,
    [
        ZIG,
        "cc",
        "-target",
        "x86_64-windows-gnu",
        "-fno-sanitize=undefined",
        "-Wno-dll-attribute-on-redeclaration",
    ]
    + extra
    + filtered,
)
PY

chmod +x \
  "$WRAP_DIR/x86_64-w64-mingw32-gcc" \
  "$WRAP_DIR/x86_64-w64-mingw32-ar" \
  "$WRAP_DIR/x86_64-w64-mingw32-ranlib" \
  "$WRAP_DIR/x86_64-w64-mingw32-dlltool"

echo "[2/5] Cross-compiling release afdec.exe (x86_64-pc-windows-gnu)..."
(
  cd "$ROOT_DIR"
  export AFDEC_ZIG_BIN="$ZIG_BIN"
  export PATH="$WRAP_DIR:$PATH"
  export CC_x86_64_pc_windows_gnu="$WRAP_DIR/x86_64-w64-mingw32-gcc"
  export AR_x86_64_pc_windows_gnu="$WRAP_DIR/x86_64-w64-mingw32-ar"
  export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$WRAP_DIR/x86_64-w64-mingw32-gcc"
  cargo build --release --target x86_64-pc-windows-gnu --bin afdec
)

echo "[3/5] Generating Windows multi-resolution AppIcon.ico & Win32 .res resource..."
TMP_WIN_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMP_WIN_BUILD"' EXIT

RES_OBJ="$TMP_WIN_BUILD/AfdecStudio.res"
python3 "$ROOT_DIR/desktop/windows/make_ico.py" \
  "$TMP_WIN_BUILD/AppIcon.ico" \
  "$RES_OBJ" \
  "$ROOT_DIR/desktop/windows/AfdecStudio.manifest"

echo "[4/5] Compiling native Win32 GUI launcher (Afdec Studio.exe)..."
rm -rf "$PKG_DIR" "$ZIP_PATH"
mkdir -p "$PKG_DIR"

"$ZIG_BIN" cc \
  -target x86_64-windows-gnu \
  -O2 -s \
  -municode \
  -Wl,--subsystem,windows \
  -Wall -Wextra \
  "$ROOT_DIR/desktop/windows/AfdecStudioWin.c" \
  "$RES_OBJ" \
  -luser32 -lshell32 -lkernel32 -ladvapi32 -lgdi32 \
  -o "$PKG_DIR/Afdec Studio.exe"

cp "$ROOT_DIR/target/x86_64-pc-windows-gnu/release/afdec.exe" "$PKG_DIR/afdec.exe"

# Write UTF-8 with BOM README so Windows Notepad renders Chinese cleanly
python3 - "$PKG_DIR/使用说明.txt" <<'PY'
import sys
text = (
    "Afdec Studio (Windows x64)\r\n"
    "========================================\r\n\r\n"
    "1. 双击「Afdec Studio.exe」即可启动独立桌面工作台窗口（无黑色控制台弹窗）。\r\n"
    "   - 也可以把任意 .swf 文件或游戏目录直接拖到 Afdec Studio.exe 图标上打开。\r\n"
    "   - 关闭桌面窗口时会自动关闭后台 afdec.exe 引擎，不残留进程。\r\n\r\n"
    "2. 两种连接 AI 的方式：\r\n"
    "   - 🔑 配置 API Key：支持 OpenAI、DeepSeek、Anthropic Claude、Google Gemini、OpenRouter、硅基流动、Ollama 及任意兼容接口，在窗口内直接对话驱动 28 个 SWF 工具。\r\n"
    "   - ⌘ 链接自己的 CLI（免填配置）：点右上角「链接自己的 CLI」，一键复制接入提示词直接发给你的 Claude Code / Codex / Gemini CLI / Cursor，\r\n"
    "     它会自动接入本机实时共享 MCP 引擎，工具调用与 SWF 预览实时同步到当前窗口。\r\n\r\n"
    "3. 命令行直接运行（PowerShell / Windows Terminal）：\r\n"
    "   - .\\afdec.exe ui\r\n"
    "   - .\\afdec.exe ui --workspace C:\\path\\to\\game.swf\r\n"
    "   - .\\afdec.exe mcp\r\n\r\n"
    "配置文件保存在：%USERPROFILE%\\.afdec\\studio.json\r\n"
)
with open(sys.argv[1], "wb") as f:
    f.write(b"\xef\xbb\xbf" + text.encode("utf-8"))
PY

echo "[5/5] Creating portable archive $ZIP_PATH..."
(cd "$DIST_DIR" && zip -q -r "$ZIP_PATH" "$PKG_NAME")

echo ""
echo "✓ Built Windows x64 Portable Package:"
echo "  Folder : $PKG_DIR"
echo "  Archive: $ZIP_PATH"
