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
        .target(
            name: "OneUI",
            dependencies: ["OneKit"],
            path: "Sources/OneUI"
        ),
        .executableTarget(
            name: "OdyssaiOne",
            dependencies: ["OneKit", "OneUI"],
            path: "Sources/OdyssaiOne"
        ),
        .executableTarget(
            name: "OneSnapshot",
            dependencies: ["OneKit", "OneUI"],
            path: "Sources/OneSnapshot"
        ),
        .testTarget(
            name: "OneKitTests",
            dependencies: ["OneKit"],
            path: "Tests/OneKitTests"
        ),
    ]
)
