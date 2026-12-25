#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_NAME="Afdec Studio.app"
APP_BUNDLE="$DIST_DIR/$APP_NAME"
CONTENTS="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"

echo "[1/5] Building release afdec binary..."
(cd "$ROOT_DIR" && cargo build --release --locked --bin afdec)

echo "[2/5] Preparing macOS .app bundle structure..."
rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RES_DIR"
cp "$ROOT_DIR/desktop/macos/Info.plist" "$CONTENTS/Info.plist"
cp "$ROOT_DIR/target/release/afdec" "$RES_DIR/afdec"
chmod +x "$RES_DIR/afdec"

echo "[3/5] Generating macOS AppIcon.icns..."
TMP_ICONSET="$(mktemp -d)/AppIcon.iconset"
swift "$ROOT_DIR/desktop/macos/make_icon.swift" "$TMP_ICONSET"
iconutil -c icns "$TMP_ICONSET" -o "$RES_DIR/AppIcon.icns"
rm -rf "$(dirname "$TMP_ICONSET")"

echo "[4/5] Compiling native macOS desktop shell (WKWebView)..."
swiftc -O \
  -framework Cocoa \
  -framework WebKit \
  "$ROOT_DIR/desktop/macos/AfdecStudioApp.swift" \
  -o "$MACOS_DIR/AfdecStudio"
chmod +x "$MACOS_DIR/AfdecStudio"

echo "[5/5] Ad-hoc code signing bundle..."
codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true

echo ""
echo "✓ Built macOS Desktop App: $APP_BUNDLE"
echo "  Double-click in Finder or run: open \"$APP_BUNDLE\""
