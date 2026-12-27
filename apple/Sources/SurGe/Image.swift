import Foundation
import ImageIO

extension SurGe {
    /// Decode the first image at its original resolution, applying EXIF orientation.
    public func infer(image url: URL, resolution: Resolution = .max, fovX: Float? = nil,
                      resizeOutput: Bool = true, forceProjection: Bool = true) throws -> Prediction {
        let (rgb, width, height) = try Self.decode(url)
        return try infer(rgb: rgb, width: width, height: height, resolution: resolution,
                         fovX: fovX, resizeOutput: resizeOutput, forceProjection: forceProjection)
    }

    package static func decode(_ url: URL) throws -> ([Float], Int, Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
              ] as CFDictionary) else { throw SurGeError.invalidImage }

        let width = image.width, height = image.height
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue |
                                          CGBitmapInfo.byteOrder32Big.rawValue),
              let data = context.data else { throw SurGeError.invalidImage }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let rgb = withExtendedLifetime(context) {
            let rgba = data.assumingMemoryBound(to: UInt8.self)
            return (0..<(width * height * 3)).map { Float(rgba[$0 / 3 * 4 + $0 % 3]) / 255 }
        }
        return (rgb, width, height)
    }
}
