//! Native OS file / folder / save dialog helper (macOS `osascript`, Linux `zenity`/`kdialog`,
//! Windows PowerShell) with zero external crate dependencies.

use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickerKind {
    File,
    Folder,
    Save,
    Binary,
}

/// Opens a native OS dialog synchronously and returns `Ok(Some(path))`, `Ok(None)` on cancel,
/// or `Err(msg)` if no native dialog tool is available.
pub fn pick_path(kind: PickerKind, default_name: Option<&str>) -> Result<Option<String>, String> {
    #[cfg(target_os = "macos")]
    {
        pick_macos(kind, default_name)
    }
    #[cfg(target_os = "linux")]
    {
        pick_linux(kind, default_name)
    }
    #[cfg(target_os = "windows")]
    {
        pick_windows(kind, default_name)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (kind, default_name);
        Err("native file picker is not supported on this platform".to_owned())
    }
}

#[cfg(target_os = "macos")]
fn pick_macos(kind: PickerKind, default_name: Option<&str>) -> Result<Option<String>, String> {
    let script = match kind {
        PickerKind::File => {
            // Note: Omit `of type {"swf"}` so macOS never greys out `.swf` files when Flash Player UTI isn't registered.
            r#"POSIX path of (choose file with prompt "选择 Flash SWF 文件")"#
                .to_owned()
        }
        PickerKind::Folder => {
            r#"POSIX path of (choose folder with prompt "选择包含 SWF 的目录")"#.to_owned()
        }
        PickerKind::Binary => {
            r#"POSIX path of (choose file with prompt "选择本地 CLI 可执行文件")"#
                .to_owned()
        }
        PickerKind::Save => {
            let safe_name = default_name
                .unwrap_or("output.swf")
                .chars()
                .filter(|c| !matches!(c, '"' | '\\' | '\n' | '\r' | '\0'))
                .collect::<String>();
            let safe_name = if safe_name.is_empty() {
                "output.swf".to_owned()
            } else {
                safe_name
            };
            format!(
                r#"POSIX path of (choose file name with prompt "保存 SWF 文件" default name "{safe_name}")"#
            )
        }
    };

    let out = Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(&script)
        .output()
        .map_err(|e| format!("failed to launch macOS picker: {e}"))?;

    if out.status.success() {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if p.is_empty() {
            Ok(None)
        } else {
            Ok(Some(p))
        }
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("cancel") {
            Ok(None)
        } else {
            Err(format!("macOS picker failed: {}", stderr.trim()))
        }
    }
}

#[cfg(target_os = "linux")]
fn pick_linux(kind: PickerKind, default_name: Option<&str>) -> Result<Option<String>, String> {
    let mut cmd = Command::new("zenity");
    cmd.arg("--file-selection");
    match kind {
        PickerKind::File => {
            cmd.args(["--title=Select SWF File"]);
        }
        PickerKind::Folder => {
            cmd.args(["--directory", "--title=Select SWF Directory"]);
        }
        PickerKind::Binary => {
            cmd.args(["--title=Select CLI Executable"]);
        }
        PickerKind::Save => {
            cmd.args(["--save", "--confirm-overwrite", "--title=Save SWF File"]);
            if let Some(name) = default_name {
                cmd.arg(format!("--filename={name}"));
            }
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to launch zenity file picker: {e}"))?;
    if out.status.success() {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!p.is_empty()).then_some(p))
    } else {
        Ok(None)
    }
}

#[cfg(target_os = "windows")]
fn pick_windows(kind: PickerKind, default_name: Option<&str>) -> Result<Option<String>, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let prelude = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; \
                   Add-Type -AssemblyName System.Windows.Forms; \
                   $owner = New-Object System.Windows.Forms.Form; \
                   $owner.TopMost = $true; \
                   $owner.StartPosition = 'CenterScreen'; ";

    let body = match kind {
        PickerKind::Folder => {
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; \
             $d.Description = 'Select Flash SWF Directory'; \
             if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }"
                .to_owned()
        }
        PickerKind::Save => {
            let safe_name = default_name
                .unwrap_or("output.swf")
                .chars()
                .filter(|c| !matches!(c, '\'' | '"' | '`' | '$' | '\n' | '\r' | '\0'))
                .collect::<String>();
            let safe_name = if safe_name.is_empty() {
                "output.swf".to_owned()
            } else {
                safe_name
            };
            format!(
                "$d = New-Object System.Windows.Forms.SaveFileDialog; \
                 $d.Title = 'Save SWF File'; \
                 $d.FileName = '{safe_name}'; \
                 $d.Filter = 'SWF Files (*.swf)|*.swf|All Files (*.*)|*.*'; \
                 if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }}"
            )
        }
        PickerKind::File => {
            "$d = New-Object System.Windows.Forms.OpenFileDialog; \
             $d.Title = 'Select Flash SWF File'; \
             $d.Filter = 'SWF Files (*.swf)|*.swf|All Files (*.*)|*.*'; \
             if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }"
                .to_owned()
        }
        PickerKind::Binary => {
            "$d = New-Object System.Windows.Forms.OpenFileDialog; \
             $d.Title = 'Select Local CLI Executable'; \
             $d.Filter = 'Executables (*.exe;*.cmd;*.bat)|*.exe;*.cmd;*.bat|All Files (*.*)|*.*'; \
             if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }"
                .to_owned()
        }
    };

    let ps = format!("{prelude}{body}");
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-STA", "-Command", &ps])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("failed to launch Windows file picker: {e}"))?;
    if out.status.success() {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!p.is_empty()).then_some(p))
    } else {
        Ok(None)
    }
}
