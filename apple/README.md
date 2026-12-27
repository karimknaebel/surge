# SurGe for Apple platforms

The [Swift package](../Package.swift) runs the released FP32 `surge-large` checkpoint directly with Metal Performance Shaders and the [neighborhood attention kernel](../src/surge/ops/_neighborhood_attention_metal.metal) shared with PyTorch.
It has no third-party dependencies and embeds the shaders in the binary.
It targets macOS 13+ on Apple silicon and iOS 16+ on devices with Apple GPU family 7 or newer.

## Mac command line

Build the Mac CLI from the repository root with Xcode's Swift toolchain and download the weights once (1.46 GB, CC BY-NC 4.0).

```sh
swift build -c release
mkdir -p output/SurGe-macOS
cp .build/release/surge-infer LICENSE output/SurGe-macOS/
curl -fL https://huggingface.co/karimknaebel/surge-large/resolve/860cb8c37d6db782df94fac5861e89e4fc228aee/model.safetensors \
  -o output/SurGe-macOS/model.safetensors
output/SurGe-macOS/surge-infer path/to/image.jpg --output-dir output
```

You can move the folder and run offline. Use `--checkpoint` for a local `model.safetensors` file or its directory.
The Mac CLI defaults to the Python CLI's `--save-maps` output. The example writes `image.png`, `depth_colorized.png`, `point_map.exr`, `point_normal_map.png`, `intrinsics.json` and `fov.json` under `output/image/`.
The float32 EXR stores XYZ in RGB order. Its Z channel is depth. See [output conventions](../README.md#output-conventions).
Directory inputs preserve subdirectories. Use the Python CLI for mesh and point cloud export, background filters and viewers.

Both CLIs default to FP32 and `--forward-output-area max`. For faster inference, try `--fp16 --forward-output-area min`.
Mixed precision keeps residuals, normalization, decoder stage projections, upsampling and point reconstruction in FP32.
Prefer FP32 for nearly planar scenes where small errors can affect camera fitting.
Use `--native-output` to keep the decoder resolution or `--fov-x 60` to supply a known horizontal field of view in degrees. Run `surge-infer --help` for all supported options.

## Add SurGe to an Xcode project

1. Add `https://github.com/karimknaebel/surge.git` as a Swift package dependency at a revision containing [Package.swift](../Package.swift), or add the repository root as a local package.
2. Link the **SurGe** library to your iOS or macOS app target. The package embeds the Metal shaders.
3. Add [model.safetensors](https://huggingface.co/karimknaebel/surge-large/resolve/860cb8c37d6db782df94fac5861e89e4fc228aee/model.safetensors) (1.46 GB) to **Copy Bundle Resources**. To keep the app download smaller, you can instead download the weights once to Application Support and pass that file URL to `SurGe(weights:)`.

As in [Python](../README.md#python-api), `SurGe(weights: weights)` and `model.infer(image: imageURL)` default to FP32 and the largest trained area (`.max`).
The example below opts into FP16 mixed precision and a smaller area to reduce memory use on iPhone.
Run it off the main actor in a throwing context. `imageURL` is a local image file.

```swift
import Foundation
import SurGe

guard let weights = Bundle.main.url(forResource: "model", withExtension: "safetensors") else {
    throw CocoaError(.fileNoSuchFile)
}
let model = try SurGe(weights: weights, precision: .float16)
let result = try model.infer(image: imageURL, resolution: .min, resizeOutput: false)
let depth = result.depth        // result.width * result.height floats
let points = result.points      // interleaved XYZ, top row first
let intrinsics = result.intrinsics
```

Swift sets precision when loading the weights. Python selects it per call with `torch.autocast`. Both let you choose the forward area independently for each prediction.
Reuse the model across predictions. It caches the prepared weights and GPU buffers and retains space for the largest resolution used.
On iPhone, `resizeOutput: false` keeps the output at the model's resolution and saves memory on large photos.
Test memory use on your target devices. The image URL API decodes the full input, so consider downsampling very large photos before inference.
For in-memory input, use `model.infer(rgb: pixels, width: width, height: height)` with interleaved RGB floats in `[0, 1]`.

## Benchmarking

Use `--benchmark` to measure the median of five warm predictions, from decoded RGB through camera fitting and CPU output.
The CLI profiles GPU stages in five separate passes and checks that profiling preserves the predicted points.

```sh
output/SurGe-macOS/surge-infer image.png --benchmark --fp16 --forward-output-area min --output-dir output/small
output/SurGe-macOS/surge-infer image.png --benchmark --fp16 --forward-output-area max --output-dir output/large
```

Measurements on an M3 Pro running macOS 27.3.1 with a release Swift build and PyTorch 2.15 MPS.
Both used the same 1280×853 input image. Small and large refer to the internal decoder sizes of 624×416 and 1040×688.

| Runtime | Warm, small | Warm, large | Peak memory, small | Peak memory, large |
|---|---:|---:|---:|---:|
| Swift + Metal, `--fp32` | 370 ms | 1097 ms | 3.24 GiB | 3.96 GiB |
| Swift + Metal, `--fp16` | 292 ms | 876 ms | 1.80 GiB | 2.35 GiB |
| PyTorch MPS, `--fp32` | 597 ms | 1766 ms | 5.56 GiB | 9.89 GiB |
| PyTorch MPS, `--fp16` | 554 ms | 1548 ms | 4.48 GiB | 7.51 GiB |

The large Swift FP16 timing is the median of three benchmark runs (869, 876 and 999 ms).
With `--fp16`, Swift's mean absolute relative depth difference from PyTorch was 0.012% for small and 0.0037% for large.

Each memory measurement used a fresh Mac process for one image, including model loading and map export.
To reproduce it, prefix the CLI command with `/usr/bin/time -l`, use `--save-maps` without `--benchmark`, and read `peak memory footprint` in bytes. These figures are for the whole process on this Mac. Measure separately on iPhone.

## Tests

Run `SURGE_WEIGHTS="$PWD/output/SurGe-macOS/model.safetensors" swift test -c release` from the repository root to include the GPU comparison with the pretrained reference.
Run `SURGE_WEIGHTS="$PWD/output/SurGe-macOS/model.safetensors" uv run --extra cli pytest tests/test_apple_cli.py tests/test_neighborhood_attention_mps.py` on a Mac with MPS to check the exported maps and compare attention against an FP32 CPU reference.
