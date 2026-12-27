import Foundation
import Metal
import SurGe

func measure(_ predict: (((String, MTLCommandBuffer) -> Void)?) throws -> Prediction) throws -> Prediction {
    let reference = try predict(nil)
    var elapsed = [Double]()
    for _ in 0..<5 {
        let start = DispatchTime.now()
        _ = try predict(nil)
        elapsed.append(Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6)
    }
    print(String(format: "Warm inference median %.2f ms", elapsed.sorted()[2]))

    // Splitting command buffers affects scheduling, so profile in separate passes.
    var samples = [String: [Double]]()
    for _ in 0..<5 {
        var buffers = [(String, MTLCommandBuffer)]()
        let profiled = try predict { name, buffer in
            buffers.append((name, buffer))
        }
        var times = [String: Double]()
        var previousEnd: Double?
        for (name, buffer) in buffers {
            if let error = buffer.error { throw error }
            // MPSGraph can commit intermediate buffers. Measure between consecutive GPU markers.
            let ms = (buffer.gpuEndTime - (previousEnd ?? buffer.gpuStartTime)) * 1000
            previousEnd = buffer.gpuEndTime
            times[name, default: 0] += ms
            times[name.components(separatedBy: " / ")[0], default: 0] += ms
            times["Total GPU", default: 0] += ms
        }
        guard profiled.points == reference.points else { fail("Profiling changed the predicted points") }
        for (name, ms) in times { samples[name, default: []].append(ms) }
    }
    print("GPU stage medians")
    for (name, times) in samples.sorted(by: { $0.key < $1.key }) {
        print(String(format: "%8.2f ms  %@", times.sorted()[2], name))
    }
    return reference
}
