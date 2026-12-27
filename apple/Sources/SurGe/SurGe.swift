import Foundation
import Metal

public enum Precision: Sendable {
    /// Mixed precision. Residuals, normalization, decoder stage projections,
    /// upsampling and point reconstruction stay in FP32.
    case float16
    case float32
}

public enum SurGeError: Error {
    case unsupportedDevice
    case invalidCheckpoint(String)
    case invalidImage
    case invalidFieldOfView
    case outOfMemory
    case cameraFitFailed
}

public enum Resolution: Sendable, Equatable {
    case min, max, pixels(Int)

    func grid(width: Int, height: Int) throws -> (Int, Int) {
        let aspect = Double(width) / Double(height)
        let area: Double
        switch self {
        case .min: area = 1024
        case .max: area = 2802
        case .pixels(let pixels):
            guard pixels > 0 else { throw SurGeError.invalidImage }
            area = Double(pixels) / 256
        }
        let w = Int(sqrt(area * aspect).rounded(.toNearestOrEven))
        let h = Int(sqrt(area / aspect).rounded(.toNearestOrEven))
        guard w >= 9, h >= 9 else { throw SurGeError.invalidImage }
        // The largest QKV tensor uses signed 32-bit element offsets.
        guard w <= Int(Int32.max) / (256 * 3 * 64) / h else { throw SurGeError.outOfMemory }
        return (w, h)
    }
}

public final class SurGe {
    private let metal: Metal

    public init(weights: URL, precision: Precision = .float32) throws {
        metal = try Metal(weights: weights, precision: precision)
    }

    /// Interleaved RGB floats in [0, 1], top row first. The horizontal field of view is in degrees.
    public func infer(rgb: [Float], width: Int, height: Int, resolution: Resolution = .max,
                      fovX: Float? = nil, resizeOutput: Bool = true, forceProjection: Bool = true) throws -> Prediction {
        try infer(rgb: rgb, width: width, height: height, resolution: resolution, fovX: fovX,
                  resizeOutput: resizeOutput, forceProjection: forceProjection, profile: nil)
    }

    package func infer(rgb: [Float], width: Int, height: Int, resolution: Resolution, fovX: Float?,
                       resizeOutput: Bool, forceProjection: Bool,
                       profile: ((String, MTLCommandBuffer) -> Void)?) throws -> Prediction {
        guard width > 0, height > 0, rgb.count / 3 / width == height,
              rgb.count == width * height * 3 else { throw SurGeError.invalidImage }
        if let fovX, !(fovX > 0 && fovX < 180) { throw SurGeError.invalidFieldOfView }
        let (w, h) = try resolution.grid(width: width, height: height)
        let logits = try metal.run(profile: profile) { pass in
            let count = w * h + 1
            let x = try pass.reserveDecoder(elements: w * h * 256 * 64)
            try pass.embed(rgb, into: x, width: width, height: height, w: w, h: h)
            pass.mark("Encoder / embedding")
            let features = try pass.buffer(.features, count * 1024, mixed: true)
            for i in 0..<24 {
                try pass.transformer(x, count: count, index: i)
                if i % 6 == 5 {
                    try pass.project(x, into: features, count: count, index: i / 6)
                    pass.mark("Encoder / projections")
                }
            }

            for stage in 0..<5 {
                let name = "points_head.stages.\(stage)"
                let cols = w << stage, rows = h << stage, channels = 1024 >> stage
                try pass.inputProjection(features, into: x, name: name + ".input_projection",
                                         w: cols, h: rows, c: channels, width: width, height: height)
                let elements = cols * rows * channels
                let input = try metal.mixed ? pass.buffer(.normalized, elements, mixed: true) : x
                if metal.mixed { pass.dispatch("castInput", elements, [x, input]) }
                pass.mark("Decoder \(stage) / input")
                for block in 0..<3 {
                    try pass.decoderBlock(x, name + ".blocks.\(block)", stage: stage, input: input,
                                          w: cols, h: rows, c: channels)
                }
                if stage < 4 {
                    try pass.upsample(x, name + ".upsample", w: 2 * cols, h: 2 * rows, c: channels / 2)
                    pass.mark("Decoder \(stage) / upsampling")
                }
            }
            guard let output = pass.command.device.makeBuffer(length: w * h * 256 * 3 * 4, options: .storageModeShared)
            else { throw SurGeError.outOfMemory }
            try pass.linear(x, "points_head.stages.4.output_projection", rows: w * h * 256,
                            input: 64, output: 3, into: output)
            pass.mark("Decoder 4 / output")
            return output
        }
        return try withExtendedLifetime(logits) {
            try Prediction(logits: UnsafeBufferPointer(start: logits.contents().assumingMemoryBound(to: Float.self),
                                                      count: w * h * 256 * 3),
                           width: w * 16, height: h * 16, aspect: Float(width) / Float(height),
                           outputWidth: resizeOutput ? width : w * 16, outputHeight: resizeOutput ? height : h * 16,
                           fovX: fovX, forceProjection: forceProjection)
        }
    }
}

private extension Pass {
    // The command buffer retains each allocation until completion. Allocate once at the final stage size.
    func reserveDecoder(elements n: Int) throws -> MTLBuffer {
        _ = try buffer(.subpixels, n)
        _ = try buffer(.qkv, 3 * n, mixed: true)
        _ = try buffer(.query, n, mixed: true)
        if metal.mixed { _ = try buffer(.normalized, n, mixed: true) }
        return try buffer(.state, n)
    }

    func embed(_ rgb: [Float], into x: MTLBuffer, width: Int, height: Int, w: Int, h: Int) throws {
        guard let image = command.device.makeBuffer(bytes: rgb, length: rgb.count * 4, options: .storageModeShared)
        else { throw SurGeError.outOfMemory }
        let temp = try buffer(.projected, w * 14 * height * 3)
        let resized = try buffer(.resized, w * h * 588)
        let patches = try buffer(.patches, w * h * 588, mixed: true)
        dispatch("resizeAxis", w * 14 * height * 3, [image, temp], [width, w * 14, 3])
        dispatch("resizeAxis", w * h * 588, [temp, resized], [height, h * 14, w * 14 * 3])
        dispatch("patches", w * h * 588, [
            resized, try weight("encoder.image_mean", [1, 3, 1, 1]),
            try weight("encoder.image_std", [1, 3, 1, 1]), patches,
        ], [w])
        let tokens = try buffer(.normalized, w * h * 1024, mixed: true)
        try dense(patches, "encoder.backbone.patch_embed.proj", rows: w * h,
                  input: [3, 14, 14], output: 1024, into: tokens)
        dispatch("position", (w * h + 1) * 1024, [
            tokens, try weight("encoder.backbone.cls_token", [1, 1, 1024]),
            try weight("encoder.backbone.pos_embed", [1, 1370, 1024]), x,
            try weight("encoder.backbone.patch_embed.proj.bias", [1024], mixed: true),
        ], [w, h])
    }

    func norm(_ x: MTLBuffer, _ name: String, _ count: Int) throws -> MTLBuffer {
        let result = try buffer(.normalized, count * 1024, mixed: true)
        dispatch("layerNorm", count * 32, [
            x, try weight(name + ".weight", [1024]), try weight(name + ".bias", [1024]), result,
        ])
        return result
    }

    func transformer(_ x: MTLBuffer, count: Int, index: Int) throws {
        let name = "encoder.backbone.blocks.\(index)"
        let n = count * 1024
        let qkv = try buffer(.qkv, n * 3, mixed: true)
        try dense(norm(x, name + ".norm1", count), name + ".attn.qkv",
                  rows: count, input: [1024], output: 3072, into: qkv)
        let q = try buffer(.query, n, mixed: true)
        let k = try buffer(.key, n, mixed: true)
        let v = try buffer(.value, n, mixed: true)
        dispatch("splitHeads", n, [qkv, q, k, v, try weight(name + ".attn.qkv.bias", [3072], mixed: true)], [count])
        mark("Encoder / QKV")
        try globalAttention(q, k, v, count: count, into: qkv)
        mark("Encoder / attention")
        dispatch("mergeHeads", n, [qkv, k], [count])
        try dense(k, name + ".attn.proj", rows: count, input: [1024], output: 1024, into: qkv)
        dispatch("layerScale", n, [x, qkv, try weight(name + ".ls1.gamma", [1024]),
                                   try weight(name + ".attn.proj.bias", [1024], mixed: true)])
        mark("Encoder / attention projection")
        let hidden = try buffer(.hidden, n * 4, mixed: true)
        try dense(norm(x, name + ".norm2", count), name + ".mlp.fc1",
                  rows: count, input: [1024], output: 4096, into: hidden)
        dispatch("gelu", n * 4, [hidden, try weight(name + ".mlp.fc1.bias", [4096], mixed: true)])
        try dense(hidden, name + ".mlp.fc2", rows: count, input: [4096], output: 1024, into: qkv)
        dispatch("layerScale", n, [x, qkv, try weight(name + ".ls2.gamma", [1024]),
                                   try weight(name + ".mlp.fc2.bias", [1024], mixed: true)])
        mark("Encoder / MLP")
    }

    func project(_ x: MTLBuffer, into features: MTLBuffer, count: Int, index: Int) throws {
        let name = "encoder.output_projections.\(index)"
        let projected = try buffer(.projected, count * 1024, mixed: true)
        try dense(norm(x, "encoder.backbone.norm", count), name, rows: count,
                  input: [1024, 1, 1], output: 1024, into: projected)
        dispatch("accumulate", count * 1024, [features, projected, try weight(name + ".bias", [1024], mixed: true)],
                 [index])
    }

    func inputProjection(_ features: MTLBuffer, into x: MTLBuffer, name: String,
                         w: Int, h: Int, c: Int, width: Int, height: Int) throws {
        if c == 1024 {
            let grid = try buffer(.patches, w * h * 1026)
            dispatch("viewPlane", w * h * 1026, [features, grid], [w, h, width, height])
            try linear(grid, name, rows: w * h, input: 1026, output: c, into: x)
        } else {
            dispatch("addUV", w * h * c, [x, try weight(name + ".weight", [c, 2]), try weight(name + ".bias", [c])],
                     [w, h, width, height, c])
        }
    }

    func decoderBlock(_ x: MTLBuffer, _ name: String, stage: Int, input: MTLBuffer, w: Int, h: Int, c: Int) throws {
        // Keep the matmul results and the following elementwise passes together in cache.
        let tile = min(w * h, (1 << 21) / c)
        let qkv = try buffer(.qkv, 3 * w * h * c, mixed: true)
        let attn = name + ".attn"
        let weights = try weight(attn + ".qkv.weight", [3 * c, c], mixed: true)
        let rotary = [
            qkv, try weight(attn + ".qkv.bias", [3 * c], mixed: true),
            try weight(attn + ".q_norm.weight", [64]), try weight(attn + ".q_norm.bias", [64]),
            try weight(attn + ".k_norm.weight", [64]), try weight(attn + ".k_norm.bias", [64]),
        ]
        for start in stride(from: 0, to: w * h, by: tile) {
            let rows = min(tile, w * h - start)
            multiply(input, weights, into: qkv, rows: rows, inner: c, columns: 3 * c,
                     mixed: true, inputOffset: start * c, outputOffset: start * 3 * c)
            dispatch("normRotary", rows * c / 2, rotary, [w, c, start * c / 2])
        }
        mark("Decoder \(stage) / QKV and rotary")

        // Neighborhoods span tiles. Finish every Q/K/V row before reusing qkv as scratch.
        let attention = try neighborhood(qkv, width: w, height: h, channels: c)
        mark("Decoder \(stage) / neighborhood attention")
        let hidden = try buffer(.hidden, tile * 4 * c, mixed: true)
        let proj = try weight(attn + ".proj.weight", [c, c], mixed: true)
        let projBias = try weight(attn + ".proj.bias", [c], mixed: true)
        let fc1 = try weight(name + ".mlp.0.weight", [4 * c, c], mixed: true)
        let fc1Bias = try weight(name + ".mlp.0.bias", [4 * c], mixed: true)
        let fc2 = try weight(name + ".mlp.2.weight", [c, 4 * c], mixed: true)
        let fc2Bias = try weight(name + ".mlp.2.bias", [c], mixed: true)
        for start in stride(from: 0, to: w * h, by: tile) {
            let rows = min(tile, w * h - start)
            let offset = start * c
            multiply(attention, proj, into: qkv, rows: rows, inner: c, columns: c, mixed: true, inputOffset: offset)
            dispatch("residual", rows * c, [x, qkv, projBias, input], [c, offset])
            if metal.mixed && c == 64 {
                // Stage 4 tiles are multiples of 256 pixels. Each SIMD group processes 16.
                dispatch("decoderMLP", rows / 16 * 32, [x, input, fc1, fc1Bias, fc2, fc2Bias], [offset])
                continue
            }
            multiply(input, fc1, into: hidden, rows: rows, inner: c, columns: 4 * c, mixed: true, inputOffset: offset)
            dispatch("relu", rows * 4 * c, [hidden, fc1Bias], [4 * c])
            multiply(hidden, fc2, into: qkv, rows: rows, inner: 4 * c, columns: c, mixed: true)
            dispatch("residual", rows * c, [x, qkv, fc2Bias, input], [c, offset])
        }
        mark("Decoder \(stage) / projection and MLP")
    }

    func upsample(_ x: MTLBuffer, _ name: String, w: Int, h: Int, c: Int) throws {
        let subpixels = try buffer(.subpixels, w * h * c)
        multiply(x, try weight(name + ".resample.weight", [2 * c, c, 2, 2]), into: subpixels,
                 rows: w * h / 4, inner: 2 * c, columns: 4 * c, transpose: false)
        let bias = try weight(name + ".resample.bias", [c])
        let kernel = try weight(name + ".refine.weight", [c, c, 3, 3])
        let count = (w + 2) * (h + 2) * c
        let padded = try buffer(.qkv, count)
        dispatch("unpackPadded", count, [subpixels, bias, padded], [w, h, c])
        refine(padded, kernel, into: x, w: w, h: h, c: c)
        dispatch("bias", w * h * c, [x, try weight(name + ".refine.bias", [c])], [c])
    }
}
