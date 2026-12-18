import Cocoa

guard CommandLine.arguments.count >= 2 else {
    fputs("usage: make_icon.swift <out_dir.iconset>\n", stderr)
    exit(1)
}

let outDir = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func renderIcon(pixelSize: Int) -> Data? {
    let s = CGFloat(pixelSize)
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: pixelSize,
        pixelsHigh: pixelSize,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else { return nil }

    guard let ctx = NSGraphicsContext(bitmapImageRep: rep) else { return nil }
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext

    let inset = s * 0.08
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let radius = rect.width * 0.225
    let bgPath = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)

    // Warm Swiss architectural paper squircle (Radix Sand Light)
    cg.saveGState()
    cg.addPath(bgPath)
    cg.clip()
    let cs = CGColorSpaceCreateDeviceRGB()
    let bgColors = [
        CGColor(colorSpace: cs, components: [0.992, 0.992, 0.988, 1.0])!,
        CGColor(colorSpace: cs, components: [0.933, 0.929, 0.910, 1.0])!,
    ] as CFArray
    if let grad = CGGradient(colorsSpace: cs, colors: bgColors, locations: [0.0, 1.0]) {
        cg.drawLinearGradient(
            grad,
            start: CGPoint(x: rect.midX, y: rect.maxY),
            end: CGPoint(x: rect.midX, y: rect.minY),
            options: []
        )
    }

    // Subtle drafting corner ticks
    let tickCol = CGColor(colorSpace: cs, components: [0.78, 0.77, 0.74, 0.85])!
    cg.setStrokeColor(tickCol)
    cg.setLineWidth(max(1.0, s * 0.012))
    let m = s * 0.19
    let tLen = s * 0.065
    // Top-left & bottom-right registration marks (Cocoa y-up)
    cg.move(to: CGPoint(x: m, y: s - m - tLen))
    cg.addLine(to: CGPoint(x: m, y: s - m))
    cg.addLine(to: CGPoint(x: m + tLen, y: s - m))
    cg.move(to: CGPoint(x: s - m - tLen, y: m))
    cg.addLine(to: CGPoint(x: s - m, y: m))
    cg.addLine(to: CGPoint(x: s - m, y: m + tLen))
    cg.strokePath()
    cg.restoreGState()

    // Crisp hairline rim border
    cg.saveGState()
    cg.addPath(bgPath)
    cg.setStrokeColor(CGColor(colorSpace: cs, components: [0.81, 0.80, 0.77, 1.0])!)
    cg.setLineWidth(max(1.0, s * 0.016))
    cg.strokePath()
    cg.restoreGState()

    // Architectural geometric "A" vector monogram in Swiss Vermilion (#D13415)
    let strokeW = max(1.8, s * 0.088)
    cg.saveGState()
    cg.setStrokeColor(CGColor(colorSpace: cs, components: [0.820, 0.204, 0.082, 1.0])!)
    cg.setLineWidth(strokeW)
    cg.setLineCap(.square)
    cg.setLineJoin(.miter)

    // Left & right legs meeting at apex (y-up)
    let aPath = CGMutablePath()
    aPath.move(to: CGPoint(x: s * 0.285, y: s * 0.255))
    aPath.addLine(to: CGPoint(x: s * 0.500, y: s * 0.745))
    aPath.addLine(to: CGPoint(x: s * 0.715, y: s * 0.255))
    cg.addPath(aPath)
    cg.strokePath()

    // Horizontal crossbar
    cg.setLineWidth(max(1.5, s * 0.074))
    cg.move(to: CGPoint(x: s * 0.375, y: s * 0.415))
    cg.addLine(to: CGPoint(x: s * 0.625, y: s * 0.415))
    cg.strokePath()
    cg.restoreGState()

    // Charcoal vector anchor square at apex (#1C1B18)
    let nodeSize = s * 0.115
    let nodeRect = CGRect(
        x: s * 0.500 - nodeSize * 0.5,
        y: s * 0.745 - nodeSize * 0.5,
        width: nodeSize,
        height: nodeSize
    )
    cg.setFillColor(CGColor(colorSpace: cs, components: [0.110, 0.106, 0.094, 1.0])!)
    cg.fill(nodeRect)

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])
}

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (name, px) in specs {
    if let png = renderIcon(pixelSize: px) {
        try png.write(to: outDir.appendingPathComponent(name))
    }
}
