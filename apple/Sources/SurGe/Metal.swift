import Accelerate
import Foundation
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

final class Checkpoint {
    private struct Tensor: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    private let data: Data
    private let start: Int
    private let tensors: [String: Tensor]
    private var buffers: [String: MTLBuffer] = [:]

    init(url: URL) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count >= 8 else { throw SurGeError.invalidCheckpoint("header") }
        let length = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard length <= data.count - 8 else { throw SurGeError.invalidCheckpoint("length") }
        start = 8 + Int(length)
        tensors = try JSONDecoder().decode([String: Tensor].self, from: data[8..<start])
    }

    func load(_ name: String, _ shape: [Int], half: Bool, on device: MTLDevice,
              prepare: (MTLBuffer) throws -> MTLBuffer = { $0 }) throws -> MTLBuffer {
        if let buffer = buffers[name] { return buffer }
        let size = shape.reduce(4, *)
        guard let tensor = tensors[name], tensor.dtype == "F32", tensor.shape == shape,
              tensor.data_offsets.count == 2, tensor.data_offsets[0] >= 0,
              tensor.data_offsets[0] <= data.count - start - size,
              tensor.data_offsets[1] == tensor.data_offsets[0] + size
        else { throw SurGeError.invalidCheckpoint(name) }
        guard let buffer = device.makeBuffer(length: half ? size / 2 : size, options: .storageModeShared)
        else { throw SurGeError.outOfMemory }
        try data.withUnsafeBytes { raw in
            let src = raw.baseAddress! + start + tensor.data_offsets[0]
            if half {
                let width = vImagePixelCount(size / 4)
                var input = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src), height: 1,
                                          width: width, rowBytes: size)
                var output = vImage_Buffer(data: buffer.contents(), height: 1, width: width, rowBytes: size / 2)
                guard vImageConvert_PlanarFtoPlanar16F(&input, &output, 0) == kvImageNoError
                else { throw SurGeError.invalidCheckpoint(name) }
            } else {
                buffer.contents().copyMemory(from: src, byteCount: size)
            }
        }
        let result = try prepare(buffer)
        buffers[name] = result
        return result
    }
}

enum Workspace {
    case state, features, normalized, qkv, query, key, value, scores, hidden, projected
    case resized, patches, subpixels
}

private struct Attention {
    let graph = MPSGraph()
    let count: Int
    let shape: [NSNumber]
    let type: MPSDataType
    let query, key, value, result: MPSGraphTensor

    @available(macOS 15, iOS 18, *)
    init(count: Int, mixed: Bool) {
        self.count = count
        shape = [1, 16, NSNumber(value: count), 64]
        type = mixed ? .float16 : .float32
        query = graph.placeholder(shape: shape, dataType: type, name: "query")
        key = graph.placeholder(shape: shape, dataType: type, name: "key")
        value = graph.placeholder(shape: shape, dataType: type, name: "value")
        result = graph.scaledDotProductAttention(query: query, key: key, value: value, scale: 0.125, name: nil)
    }

    func encode(_ command: MPSCommandBuffer, _ q: MTLBuffer, _ k: MTLBuffer, _ v: MTLBuffer, into out: MTLBuffer) {
        func data(_ buffer: MTLBuffer) -> MPSGraphTensorData {
            MPSGraphTensorData(buffer, shape: shape, dataType: type)
        }
        graph.encode(to: command, feeds: [query: data(q), key: data(k), value: data(v)],
                     targetOperations: nil, resultsDictionary: [result: data(out)], executionDescriptor: nil)
    }
}

private struct Refinement {
    let graph = MPSGraph()
    let width: Int
    let height: Int
    let input, kernel, output: MPSGraphTensor

    init(width: Int, height: Int, channels: Int) {
        self.width = width
        self.height = height
        input = graph.placeholder(shape: [1, height + 2, width + 2, channels].map(NSNumber.init(value:)),
                                  dataType: .float32, name: nil)
        kernel = graph.placeholder(shape: [channels, channels, 3, 3].map(NSNumber.init(value:)),
                                   dataType: .float32, name: nil)
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
            paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
            paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .OIHW
        )!
        output = graph.convolution2D(input, weights: kernel, descriptor: descriptor, name: nil)
    }

    func encode(_ command: MPSCommandBuffer, _ padded: MTLBuffer, _ weights: MTLBuffer, into result: MTLBuffer) {
        func data(_ tensor: MPSGraphTensor, _ buffer: MTLBuffer) -> MPSGraphTensorData {
            MPSGraphTensorData(buffer, shape: tensor.shape!, dataType: .float32)
        }
        graph.encode(to: command, feeds: [input: data(input, padded), kernel: data(kernel, weights)],
                     targetOperations: nil, resultsDictionary: [output: data(output, result)], executionDescriptor: nil)
    }
}

final class Metal {
    let queue: MTLCommandQueue
    let weights: Checkpoint
    let kernels: [String: MTLComputePipelineState]
    let mixed: Bool
    private let lock = NSLock()
    private var scratch: [Workspace: MTLBuffer] = [:]
    fileprivate var attention: Attention?
    fileprivate var refinements: [Int: Refinement] = [:]

    init(weights url: URL, precision: Precision) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
              let queue = device.makeCommandQueue() else { throw SurGeError.unsupportedDevice }
        self.queue = queue
        weights = try Checkpoint(url: url)
        mixed = precision == .float16
        let scalar = mixed ? "half" : "float"
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        typedef \(scalar) Real;
        typedef \(scalar)2 Real2;

        #define D 64
        #define KH 9
        #define KW 9
        #define DIRECT_LOAD 1
        #define T Real
        #define S Real

        """ + String(decoding: PackageResources.Attention_metal, as: UTF8.self)
            + "\n" + String(decoding: PackageResources.Inference_metal, as: UTF8.self)
        let library = try device.makeLibrary(source: source, options: nil)
        kernels = try Dictionary(uniqueKeysWithValues: library.functionNames.map {
            ($0, try device.makeComputePipelineState(function: library.makeFunction(name: $0)!))
        })
    }

    func buffer(_ slot: Workspace, bytes: Int) throws -> MTLBuffer {
        if let buffer = scratch[slot], buffer.length >= bytes { return buffer }
        guard let buffer = queue.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SurGeError.outOfMemory }
        scratch[slot] = buffer
        return buffer
    }

    // One workspace per model. The result has its own storage for CPU camera recovery.
    func run(profile: ((String, MTLCommandBuffer) -> Void)? = nil,
             _ body: (Pass) throws -> MTLBuffer) throws -> MTLBuffer {
        lock.lock()
        defer { lock.unlock() }
        return try autoreleasepool {
            guard let raw = queue.makeCommandBuffer() else { throw SurGeError.outOfMemory }
            let command = MPSCommandBuffer(commandBuffer: raw)
            let result = try body(Pass(metal: self, command: command, profile: profile))
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            return result
        }
    }
}

struct Pass {
    let metal: Metal
    let command: MPSCommandBuffer
    let profile: ((String, MTLCommandBuffer) -> Void)?

    func mark(_ section: @autoclosure () -> String) {
        guard let profile else { return }
        profile(section(), command.rootCommandBuffer)
        command.commitAndContinue()
    }

    func refine(_ padded: MTLBuffer, _ weights: MTLBuffer, into result: MTLBuffer, w: Int, h: Int, c: Int) {
        // The channel count uniquely identifies a decoder stage. Keep only its latest grid.
        if metal.refinements[c]?.width != w || metal.refinements[c]?.height != h {
            metal.refinements[c] = Refinement(width: w, height: h, channels: c)
        }
        metal.refinements[c]!.encode(command, padded, weights, into: result)
    }

    func globalAttention(_ q: MTLBuffer, _ k: MTLBuffer, _ v: MTLBuffer, count: Int,
                         into output: MTLBuffer) throws {
        if #available(macOS 15, iOS 18, *) {
            if metal.attention?.count != count {
                metal.attention = Attention(count: count, mixed: metal.mixed)
            }
            metal.attention!.encode(command, q, k, v, into: output)
        } else {
            let pitch = metal.mixed ? (count + 1) & ~1 : count
            let scores = try buffer(.scores, 16 * count * pitch, mixed: true)
            multiply(q, k, into: scores, rows: count, inner: 64, columns: count, batch: 16, scale: 0.125, mixed: true)
            dispatch("softmax", 16 * count * 32, [scores], [count, pitch])
            multiply(scores, v, into: output, rows: count, inner: count, columns: 64,
                     transpose: false, batch: 16, mixed: true)
        }
    }

    func buffer(_ slot: Workspace, _ count: Int, mixed: Bool = false) throws -> MTLBuffer {
        try metal.buffer(slot, bytes: count * (mixed && metal.mixed ? 2 : 4))
    }

    func weight(_ name: String, _ shape: [Int], mixed: Bool = false) throws -> MTLBuffer {
        try metal.weights.load(name, shape, half: mixed && metal.mixed, on: command.device)
    }

    func dispatch(_ name: String, _ count: Int, _ buffers: [MTLBuffer], _ args: [Int] = []) {
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(metal.kernels[name]!)
        for (i, buffer) in buffers.enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: i)
        }
        if !args.isEmpty {
            encoder.setBytes(args.map(Int32.init), length: 4 * args.count, index: buffers.count)
        }
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func neighborhood(_ qkv: MTLBuffer, width: Int, height: Int, channels: Int) throws -> MTLBuffer {
        let output = try buffer(.query, width * height * channels, mixed: true)
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(metal.kernels["attention"]!)
        for i in 0..<3 {
            encoder.setBuffer(qkv, offset: i * channels * (metal.mixed ? 2 : 4), index: i)
        }
        encoder.setBuffer(output, offset: 0, index: 3)
        let heads = channels / 64
        for (i, var value) in [height, width, heads].enumerated() {
            encoder.setBytes(&value, length: 8, index: 4 + i)
        }
        var scale: Float = 0.125
        encoder.setBytes(&scale, length: 4, index: 7)
        let strides = [height * width * channels * 3, width * channels * 3, channels * 3, 64, 1]
        for i in 8...10 {
            encoder.setBytes(strides, length: 40, index: i)
        }
        encoder.dispatchThreadgroups(MTLSize(width: (width + 7) / 8, height: height, depth: heads),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        return output
    }

    func multiply(_ a: MTLBuffer, _ b: MTLBuffer, into result: MTLBuffer,
                  rows: Int, inner: Int, columns: Int, transpose: Bool = true, batch: Int = 1,
                  scale: Double = 1, mixed: Bool = false, inputOffset: Int = 0, outputOffset: Int = 0) {
        let half = mixed && metal.mixed
        func matrix(_ buffer: MTLBuffer, _ m: Int, _ n: Int, offset: Int = 0) -> MPSMatrix {
            let bytes = half ? 2 : 4
            let stride = (n * bytes + 3) & ~3
            return MPSMatrix(buffer: buffer, offset: offset * bytes, descriptor: MPSMatrixDescriptor(
                rows: m, columns: n, matrices: batch, rowBytes: stride, matrixBytes: m * stride,
                dataType: half ? .float16 : .float32
            ))
        }
        let op = MPSMatrixMultiplication(device: command.device, transposeLeft: false, transposeRight: transpose,
                                         resultRows: rows, resultColumns: columns, interiorColumns: inner,
                                         alpha: scale, beta: 0)
        op.encode(commandBuffer: command, leftMatrix: matrix(a, rows, inner, offset: inputOffset),
                  rightMatrix: matrix(b, transpose ? columns : inner, transpose ? inner : columns),
                  resultMatrix: matrix(result, rows, columns, offset: outputOffset))
    }

    // The following activation or residual kernel adds the bias for autocast layers.
    func dense(_ x: MTLBuffer, _ name: String, rows: Int, input: [Int], output: Int,
               into result: MTLBuffer) throws {
        let width = input.reduce(1, *)
        let weights = try metal.weights.load(name + ".weight", [output] + input, half: metal.mixed,
                                             on: command.device) { raw in
            guard let packed = command.device.makeBuffer(length: raw.length, options: .storageModePrivate)
            else { throw SurGeError.outOfMemory }
            dispatch("transposeWeights", width * output, [raw, packed], [width, output])
            // Overlap the first forward pass with loading the remaining weights.
            command.commitAndContinue()
            return packed
        }
        multiply(x, weights, into: result, rows: rows, inner: width, columns: output, transpose: false, mixed: true)
    }

    func linear(_ x: MTLBuffer, _ name: String, rows: Int, input: Int, output: Int,
                into result: MTLBuffer) throws {
        multiply(x, try weight(name + ".weight", [output, input]), into: result,
                 rows: rows, inner: input, columns: output)
        dispatch("bias", rows * output, [result, try weight(name + ".bias", [output])], [output])
    }
}
