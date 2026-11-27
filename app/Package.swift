// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "Odyssai-one",
    platforms: [.macOS(.v14)],
    targets: [
        .target(
            name: "OneKit",
            path: "Sources/OneKit"
        ),
        .executableTarget(
            name: "OdyssaiOne",
            dependencies: ["OneKit"],
            path: "Sources/OdyssaiOne"
        ),
        .testTarget(
            name: "OneKitTests",
            dependencies: ["OneKit"],
            path: "Tests/OneKitTests"
        ),
    ]
)
