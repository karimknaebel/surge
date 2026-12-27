import Foundation
import simd

public struct Prediction: Sendable {
    public let width: Int
    public let height: Int
    /// Row-major XYZ triples in the OpenCV camera frame (right, down, forward).
    public let points: [Float]
    public let depth: [Float]
    /// Normalized 3x3 camera matrix, indexed by row then column.
    public let intrinsics: [[Float]]

    init(logits: UnsafeBufferPointer<Float>, width w: Int, height h: Int, aspect: Float,
         outputWidth: Int, outputHeight: Int, fovX: Float?, forceProjection: Bool = true) throws {
        width = outputWidth
        height = outputHeight
        let diagonal = sqrt(1 + aspect * aspect)
        let (focal, shift) = try fitCamera(logits, w, h, aspect, fovX.map {
            aspect / diagonal / tan($0 * .pi / 360)
        })
        let fy = focal * diagonal / 2
        let fx = fy / aspect
        intrinsics = [[fx, 0, 0.5], [0, fy, 0.5], [0, 0, 1]]

        func axis(_ i: Int, _ source: Int, _ target: Int) -> (Int, Int, Float) {
            let position = max(0, (Float(i) + 0.5) * Float(source) / Float(target) - 0.5)
            let lo = Int(position)
            return (lo, min(source - 1, lo + 1), position - Float(lo))
        }
        let columns = (0..<width).map { axis($0, w, outputWidth) }
        var depth = [Float](), points = [Float]()
        depth.reserveCapacity(width * height)
        points.reserveCapacity(width * height * 3)
        for y in 0..<height {
            let (top, bottom, dy) = axis(y, h, height)
            let v = ((Float(y) + 0.5) / Float(height) - 0.5) / fy
            for x in 0..<width {
                let (left, right, dx) = columns[x]
                func sample(_ channel: Int) -> Float {
                    func row(_ r: Int) -> Float {
                        let offset = r * w * 3 + channel
                        return logits[offset + left * 3] * (1 - dx) + logits[offset + right * 3] * dx
                    }
                    return row(top) * (1 - dy) + row(bottom) * dy
                }
                let rawZ = exp(sample(2))
                let z = rawZ + shift
                depth.append(z)
                points.append(forceProjection ? ((Float(x) + 0.5) / Float(width) - 0.5) / fx * z : sample(0) * rawZ)
                points.append(forceProjection ? v * z : sample(1) * rawZ)
                points.append(z)
            }
        }
        self.depth = depth
        self.points = points
    }
}

private func fitCamera(_ logits: UnsafeBufferPointer<Float>, _ width: Int, _ height: Int,
                       _ aspect: Float, _ fixed: Float?) throws -> (Float, Float) {
    var samples = [(uv: SIMD2<Double>, xy: SIMD2<Double>, z: Double)]()
    let span = simd_normalize(SIMD2(Double(aspect), 1))
    for row in 0..<64 {
        for col in 0..<64 {
            let x = col * width / 64, y = row * height / 64
            let i = (y * width + x) * 3
            let uv = (SIMD2(Double(x) + 0.5, Double(y) + 0.5) / SIMD2(Double(width), Double(height)) * 2 - 1) * span
            let z = Double(exp(logits[i + 2]))
            samples.append((uv, SIMD2(Double(logits[i]), Double(logits[i + 1])) * z, z))
        }
    }

    // Eliminate focal length analytically and take Gauss-Newton steps in shift alone.
    func evaluate(_ shift: Double) -> (focal: Double, error: Double, step: Double) {
        var a = 0.0, b = 0.0, da = 0.0, db = 0.0
        if fixed == nil {
            for (uv, xy, z) in samples {
                let r = 1 / (z + shift)
                let p = xy * r
                a += dot(uv, p)
                b += dot(p, p)
                da -= dot(uv, p) * r
                db -= 2 * dot(p, p) * r
            }
        }
        let f = fixed.map(Double.init) ?? a / b
        let df = fixed == nil ? (da - f * db) / b : 0
        var error = 0.0, gradient = 0.0, curvature = 0.0
        for (uv, xy, z) in samples {
            let p = xy / (z + shift)
            let residual = f * p - uv
            let derivative = (df - f / (z + shift)) * p
            error += dot(residual, residual)
            gradient += dot(residual, derivative)
            curvature += dot(derivative, derivative)
        }
        return (f, error, curvature > 0 ? -gradient / curvature : 0)
    }

    var shift = 0.0
    var fit = evaluate(shift)
    for _ in 0..<50 {
        var step = fit.step
        var next = evaluate(shift + step)
        while next.error > fit.error && abs(step) > 1e-10 {
            step *= 0.5
            next = evaluate(shift + step)
        }
        guard next.error < fit.error else { break }
        let improvement = fit.error - next.error
        shift += step
        fit = next
        if improvement <= 1e-3 * fit.error { break }
    }
    guard fit.focal.isFinite, fit.focal > 0, fit.error.isFinite else { throw SurGeError.cameraFitFailed }
    return (Float(fit.focal), Float(shift))
}
