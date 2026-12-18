import Cocoa
import WebKit

// Usage: snap_webview <url_or_file> <out.png> <width> <height> [wait_ms] [js_file]
guard CommandLine.arguments.count >= 5 else {
    fputs("usage: snap_webview <url_or_file> <out.png> <width> <height> [wait_ms] [js_file]\n", stderr)
    exit(1)
}

let targetArg = CommandLine.arguments[1]
let outPath = CommandLine.arguments[2]
let width = Double(CommandLine.arguments[3]) ?? 1280.0
let height = Double(CommandLine.arguments[4]) ?? 800.0
let waitMs = CommandLine.arguments.count >= 6 ? (Int(CommandLine.arguments[5]) ?? 500) : 500
let jsFile = CommandLine.arguments.count >= 7 ? CommandLine.arguments[6] : nil

final class SnapDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var webView: WKWebView!

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        window = NSWindow(
            contentRect: NSRect(x: -4000, y: -4000, width: width, height: height),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(calibratedRed: 0.043, green: 0.051, blue: 0.071, alpha: 1.0)
        window.isOpaque = true

        let cfg = WKWebViewConfiguration()
        webView = WKWebView(frame: NSRect(x: 0, y: 0, width: width, height: height), configuration: cfg)
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        window.contentView = webView
        window.orderBack(nil)

        if targetArg.hasPrefix("http://") || targetArg.hasPrefix("https://"),
           let url = URL(string: targetArg) {
            webView.load(URLRequest(url: url))
        } else {
            let fileURL = URL(fileURLWithPath: targetArg)
            webView.loadFileURL(fileURL, allowingReadAccessTo: fileURL.deletingLastPathComponent())
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fputs("navigation failed: \(error.localizedDescription)\n", stderr)
        exit(2)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        fputs("provisional navigation failed: \(error.localizedDescription)\n", stderr)
        exit(2)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let takeSnap = {
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(waitMs)) {
                let snapCfg = WKSnapshotConfiguration()
                snapCfg.rect = CGRect(x: 0, y: 0, width: width, height: height)
                let scale = max(1.0, Double(self.window.backingScaleFactor))
                // Produce crisp 2x Retina pixel resolution regardless of attached display scale
                snapCfg.snapshotWidth = NSNumber(value: Int((width * (2.0 / scale)).rounded()))
                self.webView.takeSnapshot(with: snapCfg) { image, err in
                    if let err = err {
                        fputs("snapshot error: \(err.localizedDescription)\n", stderr)
                        exit(3)
                    }
                    guard let img = image,
                          let tiff = img.tiffRepresentation,
                          let rep = NSBitmapImageRep(data: tiff),
                          let png = rep.representation(using: .png, properties: [:]) else {
                        fputs("failed to encode PNG snapshot\n", stderr)
                        exit(4)
                    }
                    do {
                        let outURL = URL(fileURLWithPath: outPath)
                        try FileManager.default.createDirectory(
                            at: outURL.deletingLastPathComponent(),
                            withIntermediateDirectories: true
                        )
                        try png.write(to: outURL)
                        print("saved \(outPath) (\(rep.pixelsWide)x\(rep.pixelsHigh) px)")
                        exit(0)
                    } catch {
                        fputs("write failed: \(error.localizedDescription)\n", stderr)
                        exit(5)
                    }
                }
            }
        }

        if let jsPath = jsFile, !jsPath.isEmpty,
           let script = try? String(contentsOfFile: jsPath, encoding: .utf8) {
            // Delay slightly so Studio's async bootstrap() completes before UI interactions
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(650)) {
                webView.evaluateJavaScript(script) { _, err in
                    if let err = err {
                        fputs("js setup warning: \(err.localizedDescription)\n", stderr)
                    }
                    takeSnap()
                }
            }
        } else {
            takeSnap()
        }
    }
}

let app = NSApplication.shared
let del = SnapDelegate()
app.delegate = del
app.run()
