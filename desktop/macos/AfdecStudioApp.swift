import Cocoa
import WebKit

final class DropWebView: WKWebView {
    var onFileDropped: ((String) -> Void)?

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if hasFileURLs(sender) {
            return .copy
        }
        return super.draggingEntered(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let pb = sender.draggingPasteboard
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
           let first = urls.first {
            onFileDropped?(first.path)
            return true
        }
        return super.performDragOperation(sender)
    }

    private func hasFileURLs(_ sender: NSDraggingInfo) -> Bool {
        let pb = sender.draggingPasteboard
        return pb.canReadObject(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true])
    }
}

final class AfdecAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private var window: NSWindow!
    private var webView: DropWebView!
    private var serverProcess: Process?
    private var pendingOpenPaths: [String] = []
    private var pageLoaded = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        setupMainMenu()
        setupWindow()

        guard let afdecBin = locateAfdecBinary() else {
            showFatalAlert(
                title: "未找到 Afdec 引擎二进制",
                message: "应用包内缺少 Resources/afdec。请重新运行 scripts/package-macos.sh 进行打包。"
            )
            NSApp.terminate(nil)
            return
        }

        do {
            let launchURL = try startBackendServer(binaryURL: afdecBin)
            webView.load(URLRequest(url: launchURL))
        } catch {
            showFatalAlert(
                title: "启动 Afdec Studio 引擎失败",
                message: error.localizedDescription
            )
            NSApp.terminate(nil)
            return
        }

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopBackendServer()
    }

    func application(_ sender: NSApplication, openFile filename: String) -> Bool {
        openWorkspaceInUI(path: filename)
        return true
    }

    func application(_ sender: NSApplication, openFiles filenames: [String]) {
        for path in filenames {
            openWorkspaceInUI(path: path)
        }
        sender.reply(toOpenOrPrint: .success)
    }

    private func locateAfdecBinary() -> URL? {
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("afdec"),
           FileManager.default.isExecutableFile(atPath: bundled.path) {
            return bundled
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        for rel in ["target/release/afdec", "target/debug/afdec"] {
            let cand = cwd.appendingPathComponent(rel)
            if FileManager.default.isExecutableFile(atPath: cand.path) {
                return cand
            }
        }
        return nil
    }

    private func startBackendServer(binaryURL: URL) throws -> URL {
        let proc = Process()
        proc.executableURL = binaryURL
        proc.arguments = ["ui", "--addr", "127.0.0.1:0", "--no-open", "--print-url-json"]

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        proc.standardOutput = stdoutPipe
        proc.standardError = stderrPipe
        proc.standardInput = FileHandle.nullDevice

        try proc.run()
        self.serverProcess = proc

        // Read first JSON line emitted by `afdec ui --print-url-json`
        let stdoutHandle = stdoutPipe.fileHandleForReading
        var lineData = Data()
        while true {
            let chunk = stdoutHandle.readData(ofLength: 1)
            if chunk.isEmpty {
                break
            }
            if chunk[0] == 0x0A { // '\n'
                break
            }
            lineData.append(chunk)
        }

        // Drain stdout & stderr asynchronously so child pipes never block
        stdoutHandle.readabilityHandler = { handle in
            _ = handle.availableData
        }
        let stderrHandle = stderrPipe.fileHandleForReading
        var stderrSnapshot = Data()
        if lineData.isEmpty {
            stderrSnapshot = stderrHandle.readDataToEndOfFile()
        } else {
            stderrHandle.readabilityHandler = { handle in
                _ = handle.availableData
            }
        }

        guard !lineData.isEmpty,
              let jsonObj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
              let urlStr = jsonObj["url"] as? String,
              let url = URL(string: urlStr) else {
            let errMsg = String(data: stderrSnapshot, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw NSError(
                domain: "AfdecStudio",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: errMsg.isEmpty ? "后端未返回有效启动地址" : errMsg]
            )
        }

        return url
    }

    private func stopBackendServer() {
        guard let proc = serverProcess else { return }
        serverProcess = nil
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(1.5)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
    }

    private func setupWindow() {
        let frame = NSRect(x: 0, y: 0, width: 1360, height: 860)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Afdec Studio"
        window.minSize = NSSize(width: 480, height: 560)
        window.center()
        window.appearance = NSAppearance(named: .aqua)
        window.backgroundColor = NSColor(calibratedRed: 0.953, green: 0.953, blue: 0.945, alpha: 1.0)
        window.titlebarAppearsTransparent = true

        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        config.userContentController.add(self, name: "afdecTheme")

        webView = DropWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        webView.registerForDraggedTypes([.fileURL])
        webView.onFileDropped = { [weak self] path in
            self?.openWorkspaceInUI(path: path)
        }

        window.contentView?.addSubview(webView)
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "关于 Afdec Studio", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "隐藏 Afdec Studio", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(withTitle: "隐藏其他", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 Afdec Studio", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // File Menu
        let fileMenuItem = NSMenuItem()
        let fileMenu = NSMenu(title: "文件")
        fileMenu.addItem(withTitle: "打开 SWF 或目录…", action: #selector(menuOpenFile(_:)), keyEquivalent: "o")
        fileMenu.addItem(NSMenuItem.separator())
        fileMenu.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileMenuItem.submenu = fileMenu
        mainMenu.addItem(fileMenuItem)

        // Edit Menu (essential for Cmd+C / Cmd+V / Cmd+A / Cmd+Z in WKWebView)
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "编辑")
        editMenu.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // View Menu
        let viewMenuItem = NSMenuItem()
        let viewMenu = NSMenu(title: "视图")
        viewMenu.addItem(withTitle: "重新加载界面", action: #selector(menuReload(_:)), keyEquivalent: "r")
        viewMenuItem.submenu = viewMenu
        mainMenu.addItem(viewMenuItem)

        // Window Menu
        let winMenuItem = NSMenuItem()
        let winMenu = NSMenu(title: "窗口")
        winMenu.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "缩放", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winMenuItem.submenu = winMenu
        mainMenu.addItem(winMenuItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = winMenu
    }

    @objc private func menuOpenFile(_ sender: Any?) {
        let panel = NSOpenPanel()
        panel.title = "打开 Flash SWF 文件或游戏目录"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            openWorkspaceInUI(path: url.path)
        }
    }

    @objc private func menuReload(_ sender: Any?) {
        webView.reload()
    }

    private func openWorkspaceInUI(path: String) {
        guard pageLoaded else {
            pendingOpenPaths.append(path)
            return
        }
        guard let encoded = try? JSONSerialization.data(withJSONObject: [path]),
              let jsonArr = String(data: encoded, encoding: .utf8) else {
            return
        }
        let js = "if (window.afdecOpenPath) { window.afdecOpenPath((\(jsonArr))[0]); }"
        DispatchQueue.main.async {
            self.webView.evaluateJavaScript(js, completionHandler: nil)
        }
    }

    // MARK: - WKScriptMessageHandler

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "afdecTheme",
              let body = message.body as? [String: Any],
              let isDark = body["dark"] as? Bool else {
            return
        }
        DispatchQueue.main.async { [weak self] in
            guard let win = self?.window else { return }
            if isDark {
                win.appearance = NSAppearance(named: .darkAqua)
                win.backgroundColor = NSColor(calibratedRed: 0.055, green: 0.055, blue: 0.051, alpha: 1.0)
            } else {
                win.appearance = NSAppearance(named: .aqua)
                win.backgroundColor = NSColor(calibratedRed: 0.953, green: 0.953, blue: 0.945, alpha: 1.0)
            }
        }
    }

    // MARK: - WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        pageLoaded = true
        let queued = pendingOpenPaths
        pendingOpenPaths.removeAll()
        for p in queued {
            openWorkspaceInUI(path: p)
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let url = navigationAction.request.url,
           let host = url.host,
           host != "127.0.0.1" && host != "localhost" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    // MARK: - WKUIDelegate

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = "Afdec Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "好")
        alert.runModal()
        completionHandler()
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = "Afdec Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "确定")
        alert.addButton(withTitle: "取消")
        completionHandler(alert.runModal() == .alertFirstButtonReturn)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    private func showFatalAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "退出")
        alert.runModal()
    }
}

let app = NSApplication.shared
let delegate = AfdecAppDelegate()
app.delegate = delegate
app.run()
