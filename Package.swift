// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SurGe",
    platforms: [.macOS(.v13), .iOS(.v16)],
    products: [
        .library(name: "SurGe", targets: ["SurGe"]),
        .executable(name: "surge-infer", targets: ["SurGeCLI"]),
    ],
    targets: [
        .target(
            name: "SurGe", path: "apple/Sources/SurGe",
            resources: [
                .embedInCode("Attention.metal"),
                .embedInCode("Inference.metal"),
            ]
        ),
        .executableTarget(name: "SurGeCLI", dependencies: ["SurGe"], path: "apple/Sources/SurGeCLI"),
        .testTarget(name: "SurGeTests", dependencies: ["SurGe"], path: "apple/Tests/SurGeTests"),
    ]
)
