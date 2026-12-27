import Foundation
import SurGe
import simd

private extension Data {
    mutating func appendBinary<T>(_ value: T) {
        Swift.withUnsafeBytes(of: value) { append(contentsOf: $0) }
    }
}

extension Prediction {
    func saveMaps(to directory: URL, image input: RGBImage) throws {
        let image = input.resized(width: width, height: height)
        let mask = depth.indices.map {
            depth[$0] > 0 && depth[$0].isFinite && points[3 * $0].isFinite && points[3 * $0 + 1].isFinite
        }
        try image.png(image.bytes).write(to: directory.appendingPathComponent("image.png"))
        try savePoints(to: directory.appendingPathComponent("point_map.exr"), mask: mask)
        try image.png(depthColors(mask)).write(to: directory.appendingPathComponent("depth_colorized.png"))
        try image.png(normalColors(mask)).write(to: directory.appendingPathComponent("point_normal_map.png"))
        let fov = ["fov_x": 2 * atan(0.5 / intrinsics[0][0]) * 180 / Float.pi,
                   "fov_y": 2 * atan(0.5 / intrinsics[1][1]) * 180 / Float.pi]
        let encoder = JSONEncoder()
        try encoder.encode(intrinsics).write(to: directory.appendingPathComponent("intrinsics.json"))
        try encoder.encode(fov).write(to: directory.appendingPathComponent("fov.json"))
    }

    private func normalColors(_ mask: [Bool]) -> [UInt8] {
        func point(_ i: Int) -> SIMD3<Float> {
            SIMD3(points[3 * i], points[3 * i + 1], points[3 * i + 2])
        }
        var pixels = [UInt8](repeating: 127, count: points.count)
        for i in depth.indices where mask[i] {
            // Average the unit normals of the four adjacent triangles, as in utils3d.
            let p = point(i), x = i % width
            var sum = SIMD3<Float>.zero
            func add(_ a: Int, _ b: Int) {
                guard mask[a], mask[b] else { return }
                let n = simd_cross(point(a) - p, point(b) - p)
                sum += n / (simd_length(n) + 1e-12)
            }
            if i >= width && x > 0 { add(i - width, i - 1) }
            if x > 0 && i + width < depth.count { add(i - 1, i + width) }
            if i + width < depth.count && x + 1 < width { add(i + width, i + 1) }
            if x + 1 < width && i >= width { add(i + 1, i - width) }
            let normal = sum / (simd_length(sum) + 1e-12)
            let color = (normal * SIMD3(1, -1, -1) + 1) * 127.5
            for c in 0..<3 { pixels[3 * i + c] = UInt8(clamping: Int(color[c])) }
        }
        return pixels
    }

    private func depthColors(_ mask: [Bool]) -> [UInt8] {
        let disparity = depth.indices.compactMap { mask[$0] ? 1 / depth[$0] : nil }.sorted()
        var pixels = [UInt8](repeating: 0, count: points.count)
        guard !disparity.isEmpty else { return pixels }
        func quantile(_ q: Double) -> Float {
            let index = q * Double(disparity.count - 1)
            let i = Int(index)
            return disparity[i] + Float(index - Double(i)) * (disparity[Int(ceil(index))] - disparity[i])
        }
        let lo = quantile(0.001), hi = quantile(0.99)
        for i in depth.indices where mask[i] {
            let d = 1 / depth[i]
            if hi == lo && d == lo { continue }
            let t = min(1, max(0, (d - lo) / (hi - lo)))
            let color = turbo[min(255, Int(t * 256))]
            pixels[3 * i] = UInt8(color >> 16)
            pixels[3 * i + 1] = UInt8(truncatingIfNeeded: color >> 8)
            pixels[3 * i + 2] = UInt8(truncatingIfNeeded: color)
        }
        return pixels
    }

    // OpenEXR v2, uncompressed scanlines. RGB stores XYZ without a color transform.
    private func savePoints(to url: URL, mask: [Bool]) throws {
        let w = width, h = height
        var file = Data([0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0])
        func attribute(_ name: String, _ type: String, _ value: Data) {
            file.append(contentsOf: "\(name)\0\(type)\0".utf8)
            file.appendBinary(UInt32(value.count))
            file.append(value)
        }
        var channels = Data()
        for name in ["B", "G", "R"] {
            channels.append(contentsOf: "\(name)\0".utf8)
            channels.appendBinary(SIMD4<UInt32>(2, 0, 1, 1))
        }
        channels.append(0)
        attribute("channels", "chlist", channels)
        attribute("compression", "compression", Data([0]))
        let window = withUnsafeBytes(of: SIMD4<Int32>(0, 0, Int32(w - 1), Int32(h - 1))) { Data($0) }
        attribute("dataWindow", "box2i", window)
        attribute("displayWindow", "box2i", window)
        attribute("lineOrder", "lineOrder", Data([0]))
        let one = withUnsafeBytes(of: Float(1)) { Data($0) }
        attribute("pixelAspectRatio", "float", one)
        attribute("screenWindowCenter", "v2f", Data(count: 8))
        attribute("screenWindowWidth", "float", one)
        file.append(0)

        let start = file.count + 8 * h, rowBytes = 12 * w
        file.reserveCapacity(start + h * (rowBytes + 8))
        for y in 0..<h { file.appendBinary(UInt64(start + y * (rowBytes + 8))) }
        var row = [Float](repeating: 0, count: 3 * w)
        for y in 0..<h {
            file.appendBinary(UInt32(y))
            file.appendBinary(UInt32(rowBytes))
            for x in 0..<w {
                let i = y * w + x
                for c in 0..<3 { row[(2 - c) * w + x] = mask[i] ? points[3 * i + c] : .nan }
            }
            row.withUnsafeBytes { file.append(contentsOf: $0) }
        }
        try file.write(to: url)
    }
}

// Turbo, quantized to RGB8 as in surge.utils.vis.colorize_depth.
private let turbo: [UInt32] = [
    0x30123b, 0x311542, 0x32184a, 0x341b51, 0x351e58, 0x36215f, 0x372365, 0x38266c,
    0x392972, 0x3a2c79, 0x3b2f7f, 0x3c3285, 0x3c358b, 0x3d3791, 0x3e3a96, 0x3f3d9c,
    0x4040a1, 0x4043a6, 0x4145ab, 0x4148b0, 0x424bb5, 0x434eba, 0x4350be, 0x4353c2,
    0x4456c7, 0x4458cb, 0x455bce, 0x455ed2, 0x4560d6, 0x4563d9, 0x4666dd, 0x4668e0,
    0x466be3, 0x466de6, 0x4670e8, 0x4673eb, 0x4675ed, 0x4678f0, 0x467af2, 0x467df4,
    0x467ff6, 0x4682f8, 0x4584f9, 0x4587fb, 0x4589fc, 0x448cfd, 0x438efd, 0x4291fe,
    0x4193fe, 0x4096fe, 0x3f98fe, 0x3e9bfe, 0x3c9dfd, 0x3ba0fc, 0x39a2fc, 0x38a5fb,
    0x36a8f9, 0x34aaf8, 0x33acf6, 0x31aff5, 0x2fb1f3, 0x2db4f1, 0x2bb6ef, 0x2ab9ed,
    0x28bbeb, 0x26bde9, 0x25c0e6, 0x23c2e4, 0x21c4e1, 0x20c6df, 0x1ec9dc, 0x1dcbda,
    0x1ccdd7, 0x1bcfd4, 0x1ad1d2, 0x19d3cf, 0x18d5cc, 0x18d7ca, 0x17d9c7, 0x17dac4,
    0x17dcc2, 0x17debf, 0x18e0bd, 0x18e1ba, 0x19e3b8, 0x1ae4b6, 0x1be5b4, 0x1de7b1,
    0x1ee8af, 0x20e9ac, 0x22eba9, 0x24eca6, 0x27eda3, 0x29eea0, 0x2cef9d, 0x2ff09a,
    0x32f197, 0x35f394, 0x38f491, 0x3bf48d, 0x3ff58a, 0x42f687, 0x46f783, 0x4af880,
    0x4df97c, 0x51f979, 0x55fa76, 0x59fb72, 0x5dfb6f, 0x61fc6c, 0x65fc68, 0x69fd65,
    0x6dfd62, 0x71fd5f, 0x74fe5c, 0x78fe59, 0x7cfe56, 0x80fe53, 0x84fe50, 0x87fe4d,
    0x8bfe4b, 0x8efe48, 0x92fe46, 0x95fe44, 0x98fe42, 0x9bfd40, 0x9efd3e, 0xa1fc3d,
    0xa4fc3b, 0xa6fb3a, 0xa9fb39, 0xacfa37, 0xaef937, 0xb1f836, 0xb3f835, 0xb6f735,
    0xb9f534, 0xbbf434, 0xbef334, 0xc0f233, 0xc3f133, 0xc5ef33, 0xc8ee33, 0xcaed33,
    0xcdeb34, 0xcfea34, 0xd1e834, 0xd4e735, 0xd6e535, 0xd8e335, 0xdae236, 0xdde036,
    0xdfde36, 0xe1dc37, 0xe3da37, 0xe5d838, 0xe7d738, 0xe8d538, 0xead339, 0xecd139,
    0xedcf39, 0xefcd39, 0xf0cb3a, 0xf2c83a, 0xf3c63a, 0xf4c43a, 0xf6c23a, 0xf7c039,
    0xf8be39, 0xf9bc39, 0xf9ba38, 0xfab737, 0xfbb537, 0xfbb336, 0xfcb035, 0xfcae34,
    0xfdab33, 0xfda932, 0xfda631, 0xfda330, 0xfea12f, 0xfe9e2e, 0xfe9b2d, 0xfe982c,
    0xfd952b, 0xfd9229, 0xfd8f28, 0xfd8c27, 0xfc8926, 0xfc8624, 0xfb8323, 0xfb8022,
    0xfa7d20, 0xfa7a1f, 0xf9771e, 0xf8741c, 0xf7711b, 0xf76e1a, 0xf66b18, 0xf56817,
    0xf46516, 0xf36315, 0xf26014, 0xf15d13, 0xef5a11, 0xee5810, 0xed550f, 0xec520e,
    0xea500d, 0xe94d0d, 0xe84b0c, 0xe6490b, 0xe5460a, 0xe3440a, 0xe24209, 0xe04008,
    0xde3e08, 0xdd3c07, 0xdb3a07, 0xd93806, 0xd73606, 0xd63405, 0xd43205, 0xd23005,
    0xd02f04, 0xce2d04, 0xcb2b03, 0xc92903, 0xc72803, 0xc52602, 0xc32402, 0xc02302,
    0xbe2102, 0xbb1f01, 0xb91e01, 0xb61c01, 0xb41b01, 0xb11901, 0xae1801, 0xac1601,
    0xa91501, 0xa61401, 0xa31201, 0xa01101, 0x9d1001, 0x9a0e01, 0x970d01, 0x940c01,
    0x910b01, 0x8e0a01, 0x8b0901, 0x870801, 0x840701, 0x810602, 0x7d0502, 0x7a0402,
]
