/*
 * Afdec Studio — Native Windows Desktop Host (Win32 GUI, zero external DLLs)
 *
 * Responsibilities:
 *  1. Spawns sibling `afdec.exe ui --addr 127.0.0.1:0 --no-open --print-url-json` silently
 *     (CREATE_NO_WINDOW) attached to a Win32 Job Object (KILL_ON_JOB_CLOSE -> zero orphan engine).
 *  2. Supports dropping or passing a `.swf` file / game directory on the command line.
 *  3. Opens a standalone chromeless desktop app window using built-in Microsoft Edge (`msedge.exe --app=...`)
 *     or Chrome/Brave with an isolated per-instance profile so closing the window cleanly shuts down `afdec.exe`.
 *  4. Falls back gracefully to the system default browser + a native Win32 control dialog if no
 *     Chromium-based browser is installed.
 */

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ID_BTN_OPEN 101
#define ID_BTN_QUIT 102

static WCHAR g_fallbackUrl[2048] = {0};

static int file_exists_w(const WCHAR *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static void create_dir_recursive_w(const WCHAR *path) {
    WCHAR tmp[MAX_PATH * 2];
    size_t len = wcslen(path);
    if (len == 0 || len >= (MAX_PATH * 2 - 2)) return;
    wcscpy(tmp, path);
    for (WCHAR *p = tmp + 1; *p; ++p) {
        if (*p == L'\\' || *p == L'/') {
            if (p > tmp + 1 && *(p - 1) == L':') continue;
            WCHAR saved = *p;
            *p = L'\0';
            CreateDirectoryW(tmp, NULL);
            *p = saved;
        }
    }
    CreateDirectoryW(tmp, NULL);
}

static void delete_tree_w(const WCHAR *dir) {
    WCHAR pattern[MAX_PATH * 2];
    WIN32_FIND_DATAW ffd;
    if (_snwprintf(pattern, MAX_PATH * 2, L"%s\\*", dir) <= 0) return;
    HANDLE hFind = FindFirstFileW(pattern, &ffd);
    if (hFind == INVALID_HANDLE_VALUE) {
        RemoveDirectoryW(dir);
        return;
    }
    do {
        if (wcscmp(ffd.cFileName, L".") == 0 || wcscmp(ffd.cFileName, L"..") == 0) continue;
        WCHAR child[MAX_PATH * 2];
        if (_snwprintf(child, MAX_PATH * 2, L"%s\\%s", dir, ffd.cFileName) <= 0) continue;
        if (ffd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            delete_tree_w(child);
        } else {
            SetFileAttributesW(child, FILE_ATTRIBUTE_NORMAL);
            DeleteFileW(child);
        }
    } while (FindNextFileW(hFind, &ffd));
    FindClose(hFind);
    RemoveDirectoryW(dir);
}

/* Background thread draining child stdout/stderr pipes so `afdec.exe` never blocks. */
static DWORD WINAPI drain_pipe_thread(LPVOID param) {
    HANDLE hPipe = (HANDLE)param;
    char buf[4096];
    DWORD readBytes = 0;
    while (ReadFile(hPipe, buf, sizeof(buf), &readBytes, NULL) && readBytes > 0) {
        /* discard */
    }
    CloseHandle(hPipe);
    return 0;
}

/* Extracts `"url":"..."` from the single JSON line printed by `afdec ui --print-url-json`. */
static int extract_json_url(const char *json, char *out, size_t outCap) {
    const char *key = strstr(json, "\"url\"");
    if (!key) return 0;
    const char *colon = strchr(key + 5, ':');
    if (!colon) return 0;
    const char *q1 = strchr(colon + 1, '"');
    if (!q1) return 0;
    const char *p = q1 + 1;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < outCap) {
        if (*p == '\\' && *(p + 1)) {
            ++p;
            out[n++] = *p++;
        } else {
            out[n++] = *p++;
        }
    }
    out[n] = '\0';
    return (n > 0 && strncmp(out, "http://", 7) == 0);
}

/* Appends a single Windows CreateProcess-quoted argument to `dst`. */
static void append_quoted_arg(WCHAR *dst, size_t cap, const WCHAR *arg) {
    size_t len = wcslen(dst);
    if (len > 0 && len + 1 < cap) {
        dst[len++] = L' ';
        dst[len] = L'\0';
    }
    if (len + 2 >= cap) return;
    dst[len++] = L'"';
    size_t backslashes = 0;
    for (const WCHAR *p = arg; *p && len + 4 < cap; ++p) {
        if (*p == L'\\') {
            backslashes++;
        } else if (*p == L'"') {
            for (size_t i = 0; i < backslashes * 2 + 1 && len + 3 < cap; ++i) {
                dst[len++] = L'\\';
            }
            dst[len++] = L'"';
            backslashes = 0;
        } else {
            for (size_t i = 0; i < backslashes && len + 3 < cap; ++i) {
                dst[len++] = L'\\';
            }
            backslashes = 0;
            dst[len++] = *p;
        }
    }
    for (size_t i = 0; i < backslashes * 2 && len + 2 < cap; ++i) {
        dst[len++] = L'\\';
    }
    if (len + 2 <= cap) {
        dst[len++] = L'"';
        dst[len] = L'\0';
    }
}

static int find_chromium_app_browser(WCHAR *outPath, size_t cap) {
    static const struct {
        const WCHAR *envVar;
        const WCHAR *relPath;
    } candidates[] = {
        { L"ProgramFiles(x86)", L"Microsoft\\Edge\\Application\\msedge.exe" },
        { L"ProgramFiles",      L"Microsoft\\Edge\\Application\\msedge.exe" },
        { L"LOCALAPPDATA",      L"Microsoft\\Edge\\Application\\msedge.exe" },
        { L"ProgramFiles",      L"Google\\Chrome\\Application\\chrome.exe" },
        { L"ProgramFiles(x86)", L"Google\\Chrome\\Application\\chrome.exe" },
        { L"LOCALAPPDATA",      L"Google\\Chrome\\Application\\chrome.exe" },
        { L"ProgramFiles",      L"BraveSoftware\\Brave-Browser\\Application\\brave.exe" },
        { L"LOCALAPPDATA",      L"BraveSoftware\\Brave-Browser\\Application\\brave.exe" },
    };

    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        WCHAR base[MAX_PATH];
        DWORD n = GetEnvironmentVariableW(candidates[i].envVar, base, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) continue;
        WCHAR full[MAX_PATH * 2];
        if (_snwprintf(full, MAX_PATH * 2, L"%s\\%s", base, candidates[i].relPath) <= 0) continue;
        if (file_exists_w(full)) {
            wcsncpy(outPath, full, cap - 1);
            outPath[cap - 1] = L'\0';
            return 1;
        }
    }
    return 0;
}

static LRESULT CALLBACK fallback_wnd_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE: {
            HFONT hFont = (HFONT)GetStockObject(DEFAULT_GUI_FONT);
            HWND lbl = CreateWindowW(
                L"STATIC",
                L"Afdec Studio 本地引擎正在运行。\r\n\r\n"
                L"已在系统默认浏览器中打开工作台；关闭此窗口将自动停止后台引擎。",
                WS_CHILD | WS_VISIBLE,
                20, 18, 380, 62, hwnd, NULL, NULL, NULL
            );
            HWND b1 = CreateWindowW(
                L"BUTTON", L"重新打开工作台",
                WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                20, 92, 165, 32, hwnd, (HMENU)ID_BTN_OPEN, NULL, NULL
            );
            HWND b2 = CreateWindowW(
                L"BUTTON", L"退出并停止引擎",
                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                200, 92, 165, 32, hwnd, (HMENU)ID_BTN_QUIT, NULL, NULL
            );
            SendMessageW(lbl, WM_SETFONT, (WPARAM)hFont, TRUE);
            SendMessageW(b1, WM_SETFONT, (WPARAM)hFont, TRUE);
            SendMessageW(b2, WM_SETFONT, (WPARAM)hFont, TRUE);
            return 0;
        }
        case WM_COMMAND:
            if (LOWORD(wParam) == ID_BTN_OPEN) {
                ShellExecuteW(NULL, L"open", g_fallbackUrl, NULL, NULL, SW_SHOWNORMAL);
            } else if (LOWORD(wParam) == ID_BTN_QUIT) {
                DestroyWindow(hwnd);
            }
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

static void run_fallback_control_window(HINSTANCE hInst, HANDLE hAfdecProc) {
    ShellExecuteW(NULL, L"open", g_fallbackUrl, NULL, NULL, SW_SHOWNORMAL);

    WNDCLASSW wc;
    ZeroMemory(&wc, sizeof(wc));
    wc.lpfnWndProc = fallback_wnd_proc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"AfdecStudioFallbackWnd";
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hIcon = LoadIconW(hInst, MAKEINTRESOURCEW(1));
    RegisterClassW(&wc);

    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"Afdec Studio",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 420, 178,
        NULL, NULL, hInst, NULL
    );
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        if (WaitForSingleObject(hAfdecProc, 0) == WAIT_OBJECT_0) {
            break;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, PWSTR lpCmdLine, int nCmdShow) {
    (void)hPrev;
    (void)lpCmdLine;
    (void)nCmdShow;

    /* 1. Locate sibling `afdec.exe` */
    WCHAR exeDir[MAX_PATH * 2];
    DWORD modLen = GetModuleFileNameW(NULL, exeDir, MAX_PATH * 2);
    if (modLen == 0 || modLen >= MAX_PATH * 2) {
        MessageBoxW(NULL, L"无法获取程序路径。", L"Afdec Studio", MB_ICONERROR);
        return 1;
    }
    WCHAR *lastSlash = wcsrchr(exeDir, L'\\');
    if (lastSlash) *lastSlash = L'\0';

    WCHAR afdecExe[MAX_PATH * 2];
    _snwprintf(afdecExe, MAX_PATH * 2, L"%s\\afdec.exe", exeDir);
    if (!file_exists_w(afdecExe)) {
        _snwprintf(afdecExe, MAX_PATH * 2, L"%s\\bin\\afdec.exe", exeDir);
        if (!file_exists_w(afdecExe)) {
            MessageBoxW(
                NULL,
                L"未在同目录找到 afdec.exe 引擎核心文件。\n请确认完整解压整个 Afdec Studio 文件夹后再运行。",
                L"Afdec Studio",
                MB_ICONERROR
            );
            return 1;
        }
    }

    /* 2. Build command line for `afdec.exe ui` (+ optional dropped/arg SWF workspace) */
    WCHAR cmdLine[4096] = {0};
    append_quoted_arg(cmdLine, 4096, afdecExe);
    append_quoted_arg(cmdLine, 4096, L"ui");
    append_quoted_arg(cmdLine, 4096, L"--addr");
    append_quoted_arg(cmdLine, 4096, L"127.0.0.1:0");
    append_quoted_arg(cmdLine, 4096, L"--no-open");
    append_quoted_arg(cmdLine, 4096, L"--print-url-json");

    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc >= 2 && argv[1][0] != L'-') {
        append_quoted_arg(cmdLine, 4096, L"--workspace");
        append_quoted_arg(cmdLine, 4096, argv[1]);
    }
    if (argv) LocalFree(argv);

    /* 3. Create Job Object so closing or killing launcher ALWAYS terminates `afdec.exe` */
    HANDLE hJob = CreateJobObjectW(NULL, NULL);
    if (hJob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
        ZeroMemory(&jeli, sizeof(jeli));
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    /* 4. Create stdout + stderr pipes and launch `afdec.exe` silently */
    SECURITY_ATTRIBUTES sa;
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE hOutRead = NULL, hOutWrite = NULL;
    HANDLE hErrRead = NULL, hErrWrite = NULL;
    if (!CreatePipe(&hOutRead, &hOutWrite, &sa, 0) ||
        !CreatePipe(&hErrRead, &hErrWrite, &sa, 0)) {
        MessageBoxW(NULL, L"创建进程管道失败。", L"Afdec Studio", MB_ICONERROR);
        return 1;
    }
    SetHandleInformation(hOutRead, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hErrRead, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hOutWrite;
    si.hStdError = hErrWrite;
    si.hStdInput = INVALID_HANDLE_VALUE;

    BOOL ok = CreateProcessW(
        afdecExe,
        cmdLine,
        NULL,
        NULL,
        TRUE,
        CREATE_NO_WINDOW,
        NULL,
        exeDir,
        &si,
        &pi
    );
    CloseHandle(hOutWrite);
    CloseHandle(hErrWrite);

    if (!ok) {
        CloseHandle(hOutRead);
        CloseHandle(hErrRead);
        if (hJob) CloseHandle(hJob);
        MessageBoxW(NULL, L"启动 afdec.exe 失败。", L"Afdec Studio", MB_ICONERROR);
        return 1;
    }

    if (hJob) {
        AssignProcessToJobObject(hJob, pi.hProcess);
    }

    /* 5. Read first JSON line from stdout */
    char lineBuf[4096];
    size_t pos = 0;
    char ch = 0;
    DWORD got = 0;
    while (pos + 1 < sizeof(lineBuf) && ReadFile(hOutRead, &ch, 1, &got, NULL) && got == 1) {
        if (ch == '\n') break;
        if (ch != '\r') lineBuf[pos++] = ch;
    }
    lineBuf[pos] = '\0';

    char urlUtf8[2048];
    if (!extract_json_url(lineBuf, urlUtf8, sizeof(urlUtf8))) {
        char errBuf[2048];
        DWORD errGot = 0;
        ReadFile(hErrRead, errBuf, sizeof(errBuf) - 1, &errGot, NULL);
        errBuf[errGot] = '\0';
        WCHAR msgW[2200];
        if (errGot > 0) {
            WCHAR errW[1800];
            MultiByteToWideChar(CP_UTF8, 0, errBuf, -1, errW, 1800);
            _snwprintf(msgW, 2200, L"Afdec 引擎启动失败：\n\n%s", errW);
        } else {
            wcscpy(msgW, L"Afdec 引擎未返回有效启动地址。");
        }
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(hOutRead);
        CloseHandle(hErrRead);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        if (hJob) CloseHandle(hJob);
        MessageBoxW(NULL, msgW, L"Afdec Studio", MB_ICONERROR);
        return 1;
    }

    /* Drain remaining stdout/stderr so pipes never stall */
    HANDLE hDrainOut = CreateThread(NULL, 0, drain_pipe_thread, hOutRead, 0, NULL);
    HANDLE hDrainErr = CreateThread(NULL, 0, drain_pipe_thread, hErrRead, 0, NULL);
    if (hDrainOut) CloseHandle(hDrainOut);
    if (hDrainErr) CloseHandle(hDrainErr);

    MultiByteToWideChar(CP_UTF8, 0, urlUtf8, -1, g_fallbackUrl, 2048);

    /* 6. Launch standalone chromeless desktop window via built-in Edge/Chrome App Mode */
    WCHAR browserExe[MAX_PATH * 2];
    if (find_chromium_app_browser(browserExe, MAX_PATH * 2)) {
        WCHAR localApp[MAX_PATH];
        if (GetEnvironmentVariableW(L"LOCALAPPDATA", localApp, MAX_PATH) == 0) {
            GetTempPathW(MAX_PATH, localApp);
        }
        WCHAR profileDir[MAX_PATH * 2];
        _snwprintf(
            profileDir,
            MAX_PATH * 2,
            L"%s\\AfdecStudio\\Profiles\\run_%lu",
            localApp,
            (unsigned long)GetCurrentProcessId()
        );
        create_dir_recursive_w(profileDir);

        WCHAR appArg[2200];
        _snwprintf(appArg, 2200, L"--app=%s", g_fallbackUrl);
        WCHAR userDirArg[MAX_PATH * 2 + 32];
        _snwprintf(userDirArg, MAX_PATH * 2 + 32, L"--user-data-dir=%s", profileDir);

        WCHAR browserCmd[8192] = {0};
        append_quoted_arg(browserCmd, 8192, browserExe);
        append_quoted_arg(browserCmd, 8192, appArg);
        append_quoted_arg(browserCmd, 8192, userDirArg);
        append_quoted_arg(browserCmd, 8192, L"--window-size=1360,860");
        append_quoted_arg(browserCmd, 8192, L"--no-first-run");
        append_quoted_arg(browserCmd, 8192, L"--no-default-browser-check");
        append_quoted_arg(browserCmd, 8192, L"--disable-background-mode");
        append_quoted_arg(browserCmd, 8192, L"--disable-extensions");
        append_quoted_arg(browserCmd, 8192, L"--disable-features=msEdgeSidebarV2,msUndersideButton");

        STARTUPINFOW bsi;
        PROCESS_INFORMATION bpi;
        ZeroMemory(&bsi, sizeof(bsi));
        ZeroMemory(&bpi, sizeof(bpi));
        bsi.cb = sizeof(bsi);

        if (CreateProcessW(browserExe, browserCmd, NULL, NULL, FALSE, 0, NULL, exeDir, &bsi, &bpi)) {
            HANDLE waits[2] = { bpi.hProcess, pi.hProcess };
            WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            CloseHandle(bpi.hThread);
            CloseHandle(bpi.hProcess);
        } else {
            run_fallback_control_window(hInst, pi.hProcess);
        }

        /* Clean up per-instance browser profile cache (user config lives safely in %USERPROFILE%\.afdec) */
        Sleep(250);
        delete_tree_w(profileDir);
    } else {
        run_fallback_control_window(hInst, pi.hProcess);
    }

    /* 7. Cleanly stop backend engine */
    TerminateProcess(pi.hProcess, 0);
    WaitForSingleObject(pi.hProcess, 2000);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (hJob) CloseHandle(hJob);
    return 0;
}
