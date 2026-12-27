import Foundation
import ImageIO
import SurGe
import UniformTypeIdentifiers

struct RGBImage {
    let rgb: [Float]
    let width: Int
    let height: Int

    private init(_ rgb: [Float], width: Int, height: Int) {
        self.rgb = rgb
        self.width = width
        self.height = height
    }

    init(_ url: URL, maxSize: Int?) throws {
        let (rgb, w, h) = try SurGe.decode(url)
        let image = RGBImage(rgb, width: w, height: h)
        guard let maxSize else { self = image; return }
        let scale = Double(maxSize) / Double(max(w, h))
        let width = (Double(w) * scale).rounded(.toNearestOrEven)
        let height = (Double(h) * scale).rounded(.toNearestOrEven)
        guard width >= 1, height >= 1, width * height <= Double(Int32.max) else { throw SurGeError.invalidImage }
        self = image.resized(width: Int(width), height: Int(height), linear: scale > 1)
    }

    func resized(width: Int, height: Int, linear: Bool = false) -> RGBImage {
        if width == self.width && height == self.height { return self }

        // Match OpenCV's area resampling, with bilinear interpolation for --max-size upscaling.
        func axis(_ src: [Float], from: Int, to: Int, stride: Int) -> [Float] {
            if from == to { return src }
            let scale = Double(from) / Double(to)
            var dst = [Float](repeating: 0, count: src.count / from * to)
            for i in 0..<to {
                let start = linear ? max(0, (Double(i) + 0.5) * scale - 0.5) : Double(i) * scale
                let end = linear ? start + 1 : Double(i + 1) * scale
                for j in Int(start)..<Int(ceil(end)) {
                    let overlap = min(end, Double(j + 1)) - max(start, Double(j))
                    let weight = Float(overlap / (end - start))
                    for block in 0..<(src.count / from / stride) {
                        let a = (block * from + min(from - 1, j)) * stride
                        let b = (block * to + i) * stride
                        for k in 0..<stride { dst[b + k] += src[a + k] * weight }
                    }
                }
            }
            return dst
        }

        let rows = axis(rgb, from: self.width, to: width, stride: 3)
        let pixels = axis(rows, from: self.height, to: height, stride: width * 3)
        return RGBImage(pixels.map { ($0 * 255).rounded(.toNearestOrEven) / 255 }, width: width, height: height)
    }

    var bytes: [UInt8] { rgb.map { UInt8(clamping: Int(($0 * 255).rounded())) } }

    func png(_ pixels: [UInt8]) throws -> Data {
        let data = NSMutableData()
        guard let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
                                  bytesPerRow: width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: [], provider: CGDataProvider(data: Data(pixels) as CFData)!,
                                  decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw SurGeError.invalidImage }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }
}
