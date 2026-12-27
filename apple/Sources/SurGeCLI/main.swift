import Foundation
import Metal
import SurGe

let usage = """
Usage: surge-infer INPUT [options]

INPUT is an image or a directory of JPG, JPEG and PNG images.
  --checkpoint PATH             Local model.safetensors or its directory
                                (default: SURGE_WEIGHTS or beside the executable)
  --output-dir DIR              Write to DIR/<image stem>/ (default: output)
  --device mps                  Use the Apple GPU (only supported device)
  --forward-output-area PIXELS|min|max
                                Approximate decoder area in pixels (default: max)
  --max-size PIXELS             Resize the input's longer side before inference
  --native-output               Keep the decoder resolution
  --fov-x DEGREES               Known horizontal field of view
  --no-reproject                Keep the model's predicted X and Y coordinates
  --fp16 | --fp32               FP16 mixed precision or FP32 (default: FP32)
  --save-maps                   Save PNGs, float32 XYZ EXR and camera JSON (default)
  --benchmark                   Measure warm inference and profile GPU stages
"""

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data(("surge-infer: " + message + "\n").utf8))
    exit(1)
}

var args = CommandLine.arguments.dropFirst()
var path: String?
var weights = ProcessInfo.processInfo.environment["SURGE_WEIGHTS"].map { URL(fileURLWithPath: $0) }
    ?? Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("model.safetensors")
var output = URL(fileURLWithPath: "output")
var resolution = Resolution.max
var resize = true, reproject = true, benchmark = false
var fovX: Float?
var maxSize: Int?
var precision: Precision?

while let arg = args.popFirst() {
    let parts = arg.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
    let option = arg.hasPrefix("--") ? String(parts[0]) : arg
    var inlineValue = arg.hasPrefix("--") && parts.count == 2
    func value() -> String {
        if inlineValue {
            inlineValue = false
            return String(parts[1])
        }
        guard let next = args.popFirst(), !next.hasPrefix("--") else { fail("missing value for \(option)") }
        return next
    }
    switch option {
    case "-h", "--help": print(usage); exit(0)
    case "--checkpoint", "--weights": weights = URL(fileURLWithPath: value())
    case "--output-dir": output = URL(fileURLWithPath: value())
    case "--device":
        guard ["mps", "mps:0"].contains(value()) else { fail("the Mac CLI supports --device mps") }
    case "--fp16", "--fp32":
        let mode: Precision = option == "--fp16" ? .float16 : .float32
        if let precision, precision != mode { fail("choose either --fp16 or --fp32") }
        precision = mode
    case "--forward-output-area":
        switch value() {
        case "min": resolution = .min
        case "max": resolution = .max
        case let area:
            guard let n = Int(area), n > 0 else { fail("expected min, max or a positive pixel count") }
            resolution = .pixels(n)
        }
    case "--max": resolution = .max
    case "--max-size":
        guard let n = Int(value()), n > 0 else { fail("--max-size must be positive") }
        maxSize = n
    case "--native-output", "--native": resize = false
    case "--no-reproject": reproject = false
    case "--fov-x":
        guard let f = Float(value()), f > 0, f < 180 else { fail("--fov-x must be between 0 and 180") }
        fovX = f
    case "--save-maps": break
    case "--benchmark": benchmark = true
    default:
        guard !option.hasPrefix("-"), path == nil else { fail("unexpected argument \(option)\n\(usage)") }
        path = option
    }
    if inlineValue { fail("\(option) takes no value") }
}

guard let path else { fail(usage) }
let input = URL(fileURLWithPath: path).standardizedFileURL
if weights.hasDirectoryPath { weights.appendPathComponent("model.safetensors") }

do {
    let images: [URL]
    if input.hasDirectoryPath {
        let files = FileManager.default.enumerator(at: input, includingPropertiesForKeys: [.isRegularFileKey],
                                                   options: .producesRelativePathURLs)
        images = (files?.compactMap { $0 as? URL } ?? []).filter {
            ["jpg", "jpeg", "png"].contains($0.pathExtension.lowercased()) &&
                (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }.sorted { $0.path < $1.path }
    } else {
        images = [input]
    }
    guard !images.isEmpty else { fail("no images in \(input.path)") }
    let model = try SurGe(weights: weights, precision: precision ?? .float32)
    for url in images {
        try autoreleasepool {
            let image = try RGBImage(url, maxSize: maxSize)
            func predict(_ profile: ((String, MTLCommandBuffer) -> Void)?) throws -> Prediction {
                try model.infer(rgb: image.rgb, width: image.width, height: image.height, resolution: resolution,
                                fovX: fovX, resizeOutput: resize, forceProjection: reproject, profile: profile)
            }
            let result = try benchmark ? measure(predict) : predict(nil)
            let relative = input.hasDirectoryPath ? url.relativePath : url.lastPathComponent
            let directory = output.appendingPathComponent(relative).deletingPathExtension()
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try result.saveMaps(to: directory, image: image)
            print("Wrote \(result.width) × \(result.height) prediction to \(directory.path)")
        }
    }
} catch {
    fail(String(describing: error))
}
