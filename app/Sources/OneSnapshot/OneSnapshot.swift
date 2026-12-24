import AppKit
import Foundation
import OneKit
import OneUI
import SwiftUI

/// Writes one PNG per scenario, in light then dark mode (suffix `-dark`). Exits 0 if all are written, 1 otherwise.
/// Rendering goes through a real AppKit view (`NSHostingView`) in an off-screen window: native controls
/// (segmented control, bordered buttons) and scroll areas are therefore drawn as they appear on screen.
@main
enum OneSnapshot {
    @MainActor
    static func main() {
        _ = NSApplication.shared
        NSApplication.shared.setActivationPolicy(.accessory)

        // Text language: fr by default; `en` for English captures (to be written to another folder).
        guard CommandLine.arguments.count == 2 || CommandLine.arguments.count == 3 else {
            fail("usage: OneSnapshot <output folder> [fr|en]")
        }
        if CommandLine.arguments.count == 3 {
            switch CommandLine.arguments[2] {
            case "fr": Copy.setLanguage(.fr)
            case "en": Copy.setLanguage(.en)
            default: fail("unknown language: \(CommandLine.arguments[2]) (fr or en)")
            }
        }
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            for snapshot in Snapshot.all {
                for dark in [false, true] {
                    let name = dark ? "\(snapshot.name)-dark" : snapshot.name
                    let url = directory.appendingPathComponent("\(name).png")
                    try render(snapshot, dark: dark, to: url)
                    print(url.path)
                }
            }
        } catch {
            fail("render failed: \(error)")
        }
        exit(0)
    }

    /// Renders a view in an off-screen window, at its width, and writes the PNG. The height comes from the layout.
    @MainActor
    private static func render(_ snapshot: Snapshot, dark: Bool, to url: URL) throws {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let view = snapshot.view
            .background(Color(nsColor: .windowBackgroundColor))
            .environment(\.colorScheme, dark ? .dark : .light)

        // Fixed height (windows) or computed by the layout (menus, sheets).
        let fixedHeight = snapshot.height
        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: fixedHeight ?? 100)

        // Borderless, off-screen, never active window: it only serves to run the layout.
        let window = NSWindow(
            contentRect: host.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.isOpaque = true
        window.appearance = appearance
        window.backgroundColor = .windowBackgroundColor
        window.setFrameOrigin(NSPoint(x: -20_000, y: -20_000))
        window.contentView = host

        let height = fixedHeight ?? ceil(host.fittingSize.height)
        guard height > 0 else {
            throw SnapshotError.renderFailed(snapshot.name)
        }
        window.setContentSize(NSSize(width: snapshot.width, height: height))
        host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: height)
        window.orderBack(nil)

        host.layoutSubtreeIfNeeded()
        // Let the event loop run: SwiftUI finalizes the layout and native controls.
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        host.layoutSubtreeIfNeeded()
        // A measurement made during layout (height preferences) may change the height: we adjust.
        // Only without a fixed height: a window keeps its reference size.
        let settled = fixedHeight == nil ? ceil(host.fittingSize.height) : height
        if settled > 0, settled != height {
            window.setContentSize(NSSize(width: snapshot.width, height: settled))
            host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: settled)
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            host.layoutSubtreeIfNeeded()
        }

        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
            throw SnapshotError.renderFailed(snapshot.name)
        }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        window.orderOut(nil)

        guard let png = bitmap.representation(using: .png, properties: [:]), !png.isEmpty else {
            throw SnapshotError.encodeFailed(snapshot.name)
        }
        try png.write(to: url)
    }

    private static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }
}

enum SnapshotError: Error {
    case renderFailed(String)
    case encodeFailed(String)
}
