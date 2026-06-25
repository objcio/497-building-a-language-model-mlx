// swift-tools-version: 6.3
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Micrograd",
    products: [
        // Products define the executables and libraries a package produces, making them visible to other packages.
        .library(
            name: "Micrograd",
            targets: ["Micrograd"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.10.0"),
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        // Targets can depend on other targets in this package and products from dependencies.
        .target(
            name: "Micrograd"
        ),
        .testTarget(
            name: "MicrogradTests",
            dependencies: [
                "Micrograd",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            resources: [.copy("names.txt")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
