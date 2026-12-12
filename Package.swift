// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "IrodoriANE",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [.library(name: "IrodoriANE", targets: ["IrodoriANE"])],
    targets: [
        .target(
            name: "IrodoriANE",
            path: "src",
            exclude: ["unicode-data.inc"],
            publicHeadersPath: "include",
            cxxSettings: [.headerSearchPath(".")],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("CoreML"),
                .linkedFramework("Accelerate")
            ]
        ),
        .testTarget(name: "IrodoriANETests", dependencies: ["IrodoriANE"], path: "tests/swift")
    ],
    cxxLanguageStandard: .cxx17
)
