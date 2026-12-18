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

    // Obsidian studio squircle background
    cg.saveGState()
    cg.addPath(bgPath)
    cg.clip()
    let cs = CGColorSpaceCreateDeviceRGB()
    let bgColors = [
        CGColor(colorSpace: cs, components: [0.11, 0.14, 0.21, 1.0])!,
        CGColor(colorSpace: cs, components: [0.045, 0.055, 0.082, 1.0])!,
    ] as CFArray
    if let grad = CGGradient(colorsSpace: cs, colors: bgColors, locations: [0.0, 1.0]) {
        cg.drawLinearGradient(
            grad,
            start: CGPoint(x: rect.minX, y: rect.maxY),
            end: CGPoint(x: rect.maxX, y: rect.minY),
            options: []
        )
    }

    // Subtle warm radial glow behind emblem
    let glowColors = [
        CGColor(colorSpace: cs, components: [0.96, 0.62, 0.04, 0.28])!,
        CGColor(colorSpace: cs, components: [0.96, 0.62, 0.04, 0.0])!,
    ] as CFArray
    if let glow = CGGradient(colorsSpace: cs, colors: glowColors, locations: [0.0, 1.0]) {
        let center = CGPoint(x: s * 0.5, y: s * 0.52)
        cg.drawRadialGradient(glow, startCenter: center, startRadius: 0, endCenter: center, endRadius: s * 0.36, options: [])
    }
    cg.restoreGState()

    // Crisp rim highlight
    cg.saveGState()
    cg.addPath(bgPath)
    cg.setStrokeColor(CGColor(colorSpace: cs, components: [1.0, 1.0, 1.0, 0.14])!)
    cg.setLineWidth(max(1.0, s * 0.012))
    cg.strokePath()
    cg.restoreGState()

    // Geometric Flash-bolt / vector node emblem
    let bolt = CGMutablePath()
    bolt.move(to: CGPoint(x: s * 0.55, y: s * 0.80))
    bolt.addLine(to: CGPoint(x: s * 0.29, y: s * 0.47))
    bolt.addLine(to: CGPoint(x: s * 0.48, y: s * 0.47))
    bolt.addLine(to: CGPoint(x: s * 0.43, y: s * 0.20))
    bolt.addLine(to: CGPoint(x: s * 0.71, y: s * 0.54))
    bolt.addLine(to: CGPoint(x: s * 0.52, y: s * 0.54))
    bolt.closeSubpath()

    cg.saveGState()
    cg.addPath(bolt)
    cg.clip()
    let boltColors = [
        CGColor(colorSpace: cs, components: [0.99, 0.78, 0.22, 1.0])!,
        CGColor(colorSpace: cs, components: [0.93, 0.42, 0.06, 1.0])!,
    ] as CFArray
    if let boltGrad = CGGradient(colorsSpace: cs, colors: boltColors, locations: [0.0, 1.0]) {
        cg.drawLinearGradient(
            boltGrad,
            start: CGPoint(x: s * 0.3, y: s * 0.8),
            end: CGPoint(x: s * 0.7, y: s * 0.2),
            options: []
        )
    }
    cg.restoreGState()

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
