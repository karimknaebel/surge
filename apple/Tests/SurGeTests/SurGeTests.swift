import XCTest
@testable import SurGe

final class SurGeTests: XCTestCase {
    func testGrid() throws {
        let (w, h) = try Resolution.min.grid(width: 1280, height: 853)
        XCTAssertEqual(w, 39)
        XCTAssertEqual(h, 26)
        let (portraitW, portraitH) = try Resolution.max.grid(width: 853, height: 1280)
        XCTAssertEqual(portraitW, 43)
        XCTAssertEqual(portraitH, 65)
        let (customW, customH) = try Resolution.pixels(320 * 240).grid(width: 640, height: 480)
        XCTAssertEqual(customW, 20)
        XCTAssertEqual(customH, 15)
        XCTAssertThrowsError(try Resolution.pixels(0).grid(width: 640, height: 480))
        XCTAssertThrowsError(try Resolution.min.grid(width: 100, height: 1))
    }

    func testCameraAndResize() throws {
        let w = 96, h = 64
        let fx: Float = 0.8, fy: Float = 1.2, shift: Float = 0.25
        var logits = [Float]()
        for y in 0..<h {
            for x in 0..<w {
                let z = 1 + Float(x + y) / 100
                let u = (Float(x) + 0.5) / Float(w) - 0.5
                let v = (Float(y) + 0.5) / Float(h) - 0.5
                logits += [u / fx * (z + shift) / z, v / fy * (z + shift) / z, log(z)]
            }
        }
        for fov in [nil, 360 * atan(0.5 / fx) / .pi] {
            let result = try logits.withUnsafeBufferPointer {
                try Prediction(logits: $0, width: w, height: h, aspect: 1.5,
                               outputWidth: 48, outputHeight: 32, fovX: fov)
            }
            XCTAssertEqual(result.intrinsics[0][0], fx, accuracy: 1e-5)
            XCTAssertEqual(result.intrinsics[1][1], fy, accuracy: 1e-5)
            let z = exp((2 * log(Float(1.01)) + log(Float(1.02))) / 4) + shift
            XCTAssertEqual(result.depth[0], z, accuracy: 1e-5)
            XCTAssertEqual(result.points[0], (0.5 / 48 - 0.5) * z / fx, accuracy: 1e-5)
            XCTAssertEqual(result.points[1], (0.5 / 32 - 0.5) * z / fy, accuracy: 1e-5)
            XCTAssertEqual(result.points[2], result.depth[0])
            let raw = try logits.withUnsafeBufferPointer {
                try Prediction(logits: $0, width: w, height: h, aspect: 1.5,
                               outputWidth: 48, outputHeight: 32, fovX: fov, forceProjection: false)
            }
            XCTAssertEqual(raw.depth, result.depth)
            for c in 0..<2 {
                let mean = [0, 1, w, w + 1].map { logits[3 * $0 + c] }.reduce(0, +) / 4
                XCTAssertEqual(raw.points[c], mean * (z - shift), accuracy: 1e-5)
            }
        }
    }

    private func weightsURL() throws -> URL {
        guard let weights = ProcessInfo.processInfo.environment["SURGE_WEIGHTS"] else {
            throw XCTSkip("Set SURGE_WEIGHTS to model.safetensors to run GPU inference")
        }
        return URL(fileURLWithPath: weights)
    }

    private func checkerboard(width: Int) -> [Float] {
        var image = [Float]()
        for y in 0..<512 {
            for x in 0..<width {
                image.append(Float(x) / Float(width - 1))
                image.append(Float(y) / 511)
                image.append(Float((x / 64 + y / 64) % 2))
            }
        }
        return image
    }

    func testPretrained() throws {
        let model = try SurGe(weights: weightsURL())
        let result = try model.infer(rgb: checkerboard(width: 512), width: 512, height: 512, resolution: .min)
        // Same checkerboard and RTX 3090 samples as tests/test_pretrained_surge.py.
        XCTAssertTrue(result.points.allSatisfy(\.isFinite))
        XCTAssertEqual(result.points[0], -0.370848, accuracy: 0.00038)
        XCTAssertEqual(result.depth[0], 0.694630, accuracy: 0.0007)
        XCTAssertEqual(result.depth[292 * 512 + 292], 0.700862, accuracy: 0.00071)
        XCTAssertEqual(result.depth.last!, 0.701725, accuracy: 0.00071)
    }

    func testMixedPrecisionAcrossShapes() throws {
        let model = try SurGe(weights: weightsURL(), precision: .float16)
        let square = checkerboard(width: 512)
        // A nearly planar checkerboard poorly constrains simultaneous focal and shift recovery.
        let first = try model.infer(rgb: square, width: 512, height: 512, resolution: .min, fovX: 60)
        let image = checkerboard(width: 384)
        let portrait = try model.infer(rgb: image, width: 384, height: 512, resolution: .min)
        let large = try model.infer(rgb: image, width: 384, height: 512, fovX: 60, resizeOutput: false)
        let repeated = try model.infer(rgb: square, width: 512, height: 512, resolution: .min, fovX: 60)

        // PyTorch 2.15 MPS with float16 autocast on an M3 Pro.
        XCTAssertEqual(first.depth[0], 0.643458, accuracy: 0.001)
        XCTAssertEqual(first.depth[292 * 512 + 292], 0.649777, accuracy: 0.001)
        XCTAssertEqual(portrait.depth[0], 0.765413, accuracy: 0.002)
        XCTAssertEqual(portrait.intrinsics[0][0], 1.160173, accuracy: 0.003)
        XCTAssertTrue(portrait.points.allSatisfy(\.isFinite))
        XCTAssertEqual(large.width, 736)
        XCTAssertEqual(large.height, 976)
        XCTAssertEqual(large.depth[0], 0.611896, accuracy: 0.001)
        XCTAssertEqual(large.depth[435841], 0.622622, accuracy: 0.001)
        XCTAssertEqual(large.depth.last!, 0.623135, accuracy: 0.001)
        XCTAssertTrue(first.depth == repeated.depth)
    }
}
