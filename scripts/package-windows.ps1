#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $RootDir "dist"
$PkgName = "AfdecStudio-Windows-x64"
$PkgDir  = Join-Path $DistDir $PkgName
$ZipPath = Join-Path $DistDir "$PkgName.zip"

Write-Host "[1/5] Building release afdec.exe..."
Push-Location $RootDir
try {
    cargo build --release --locked --bin afdec
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}

Write-Host "[2/5] Preparing staging directory..."
if (Test-Path $PkgDir) { Remove-Item -Recurse -Force $PkgDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
New-Item -ItemType Directory -Force -Path $PkgDir | Out-Null

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("afdec-win-build-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    Copy-Item (Join-Path $RootDir "desktop\windows\AfdecStudio.rc") $TmpDir
    Copy-Item (Join-Path $RootDir "desktop\windows\AfdecStudio.manifest") $TmpDir

    Write-Host "[3/5] Generating AppIcon.ico & Win32 .res resource..."
    $IcoPath = Join-Path $TmpDir "AppIcon.ico"
    $ResFile = Join-Path $TmpDir "AfdecStudio.res"
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PyCmd) { $PyCmd = Get-Command python3 -ErrorAction SilentlyContinue }
    if ($PyCmd) {
        & $PyCmd.Source (Join-Path $RootDir "desktop\windows\make_ico.py") $IcoPath $ResFile (Join-Path $RootDir "desktop\windows\AfdecStudio.manifest")
        if ($LASTEXITCODE -ne 0) { throw "make_ico.py failed" }
    } else {
        throw "Python 3 is required to generate AppIcon.ico and AfdecStudio.res."
    }

    Write-Host "[4/5] Compiling native Win32 GUI launcher (Afdec Studio.exe)..."
    $SrcC = Join-Path $RootDir "desktop\windows\AfdecStudioWin.c"
    $OutExe = Join-Path $PkgDir "Afdec Studio.exe"

    $ClCmd = Get-Command cl.exe -ErrorAction SilentlyContinue
    $ZigCmd = Get-Command zig.exe -ErrorAction SilentlyContinue
    $GccCmd = Get-Command gcc.exe -ErrorAction SilentlyContinue
    $WindresCmd = Get-Command windres.exe -ErrorAction SilentlyContinue

    if ($ClCmd) {
        Push-Location $TmpDir
        try {
            & $ClCmd.Source /nologo /utf-8 /O2 /W3 /DUNICODE /D_UNICODE /D_CRT_SECURE_NO_WARNINGS $SrcC $ResFile "/Fe:$OutExe" /link /SUBSYSTEM:WINDOWS user32.lib shell32.lib kernel32.lib advapi32.lib gdi32.lib
            if ($LASTEXITCODE -ne 0) { throw "cl.exe failed" }
        } finally {
            Pop-Location
        }
    } elseif ($ZigCmd) {
        Push-Location $TmpDir
        try {
            & $ZigCmd.Source cc -target x86_64-windows-gnu -O2 -s -municode "-Wl,--subsystem,windows" $SrcC $ResFile -luser32 -lshell32 -lkernel32 -ladvapi32 -lgdi32 -o $OutExe
            if ($LASTEXITCODE -ne 0) { throw "zig cc failed" }
        } finally {
            Pop-Location
        }
    } elseif ($GccCmd -and $WindresCmd) {
        Push-Location $TmpDir
        try {
            $ResObj = Join-Path $TmpDir "AfdecStudio.res.o"
            & $WindresCmd.Source $ResFile -O coff -o $ResObj
            if ($LASTEXITCODE -ne 0) { throw "windres failed" }
            & $GccCmd.Source -O2 -s -mwindows -municode $SrcC $ResObj -luser32 -lshell32 -lkernel32 -ladvapi32 -lgdi32 -o $OutExe
            if ($LASTEXITCODE -ne 0) { throw "gcc failed" }
        } finally {
            Pop-Location
        }
    } else {
        throw "No C compiler found (install MSVC Build Tools, Zig, or MinGW-w64)."
    }

    Copy-Item (Join-Path $RootDir "target\release\afdec.exe") (Join-Path $PkgDir "afdec.exe")

    $Readme = @"
Afdec Studio (Windows x64)
========================================

1. 双击「Afdec Studio.exe」即可启动独立桌面工作台窗口（无黑色控制台弹窗）。
   - 也可以把任意 .swf 文件或游戏目录直接拖到 Afdec Studio.exe 图标上打开。
   - 关闭桌面窗口时会自动关闭后台 afdec.exe 引擎，不残留进程。

2. 两种连接 AI 的方式：
   - 🔑 配置 API Key：支持 OpenAI、DeepSeek、Anthropic Claude、Google Gemini、OpenRouter、硅基流动、Ollama 及任意兼容接口，在窗口内直接对话驱动 28 个 SWF 工具。
   - ⌘ 链接自己的 CLI（免填配置）：点右上角「链接自己的 CLI」，一键复制接入提示词直接发给你的 Claude Code / Codex / Gemini CLI / Cursor，
     它会自动接入本机实时共享 MCP 引擎，工具调用与 SWF 预览实时同步到当前窗口。

3. 命令行直接运行（PowerShell / Windows Terminal）：
   - .\afdec.exe ui
   - .\afdec.exe ui --workspace C:\path\to\game.swf
   - .\afdec.exe mcp

配置文件保存在：%USERPROFILE%\.afdec\studio.json
"@
    [System.IO.File]::WriteAllText((Join-Path $PkgDir "使用说明.txt"), $Readme, (New-Object System.Text.UTF8Encoding($true)))

    Write-Host "[5/5] Creating portable archive $ZipPath..."
    Compress-Archive -Path $PkgDir -DestinationPath $ZipPath -Force
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "Built Windows x64 Portable Package:"
Write-Host "  Folder : $PkgDir"
Write-Host "  Archive: $ZipPath"
