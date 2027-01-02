<h1 align="center">SurGe: Improved Surface Geometry in&nbsp;Point&nbsp;Maps</h1>

<p align="center">
  <strong>NeurIPS&nbsp;2026</strong> &nbsp;&nbsp;
  <a href="https://karimknaebel.com/papers/surge.pdf">Paper</a> &nbsp;&nbsp;
  <a href="https://arxiv.org/abs/2605.31577">arXiv</a> &nbsp;&nbsp;
  <a href="https://vision.rwth-aachen.de/surge">Project&nbsp;page</a> &nbsp;&nbsp;
  <a href="https://huggingface.co/karimknaebel/surge-large/tree/main">Weights</a> &nbsp;&nbsp;
  <a href="https://huggingface.co/spaces/karimknaebel/surge"><strong>Try&nbsp;the&nbsp;demo</strong></a> &nbsp;&nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <img src="https://karimknaebel.github.io/storage/surge/figures/teaser.avif" width="800" alt="A 3D point map of a tree and building rotates into alignment with the original photograph.">
  <br>
  <em>Point maps from a single image with accurate local surface geometry.</em>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;&nbsp;
  <a href="#python-api">Python</a> &nbsp;&nbsp;
  <a href="apple/README.md">Swift&nbsp;&amp;&nbsp;Metal</a> &nbsp;&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;&nbsp;
  <a href="#training">Training</a> &nbsp;&nbsp;
  <a href="#architecture">Architecture</a>
</p>

## News and releases

- 2026-12-28: Added [standalone Swift and Metal inference](apple/README.md) for macOS and iOS.
- 2026-12-10: Training code released.
- 2026-11-09: Replaced NATTEN with [custom Triton and Metal kernels](src/surge/ops) for Neighborhood Attention.
- 2026-09-25: Accepted to [NeurIPS 2026](https://neurips.cc/Conferences/2026).
- 2026-08-21: Evaluation code released.
- 2026-06-01: arXiv v1, inference code, weights, and demo released.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then run SurGe on a single photo. Replace `path/to/image.jpg` with your image path.

```bash
git clone https://github.com/karimknaebel/surge
cd surge
uv sync --all-extras
uv run surge-infer path/to/image.jpg --save-maps --save-glb --save-ply
```

The first run downloads the [surge-large weights](https://huggingface.co/karimknaebel/surge-large/tree/main).
For `image.jpg`, you'll find the textured mesh, point cloud, maps, and camera metadata in `output/image/`.
See [output conventions](#output-conventions) for the full list of files.

- **Browser** · Try the [hosted Gradio demo](https://huggingface.co/spaces/karimknaebel/surge) or [run it with your local checkout](https://huggingface.co/spaces/karimknaebel/surge/blob/main/README.md#use-a-local-surge-checkout).
- **macOS and iOS** · Use the [Swift package or Mac CLI](apple/README.md) to run inference with Metal, without Python or PyTorch.

### Installation

The quickstart installs the dependencies for inference, evaluation, and training in `.venv/`.
Use `uv run` for the commands below or activate the environment with `source .venv/bin/activate`.

To use SurGe as a library in an existing Python 3.12+ project, install just the core package.

```bash
uv add git+https://github.com/karimknaebel/surge
```

<details>
<summary>Install with pip</summary>

For a local checkout, run `pip install -e ".[cli,eval,train]"` from the repository root.
For the library alone, run `pip install git+https://github.com/karimknaebel/surge`.

</details>

## Inference

### Python API

Pass RGB images as `(B, 3, H, W)` tensors with values in `[0, 1]`. Skip ImageNet normalization.
This example runs on CUDA and returns a point map, depth map, and camera intrinsics.

```python
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from surge import SurGe

model = SurGe.from_pretrained("karimknaebel/surge-large").cuda()
image = to_tensor(Image.open("path/to/image.jpg").convert("RGB")).unsqueeze(0)

with torch.autocast("cuda", dtype=torch.float16):
    result = model.infer(image)

points = result["points"]          # (B, H, W, 3)
depth = result["depth"]            # (B, H, W)
intrinsics = result["intrinsics"]  # (B, 3, 3)
```

### Inference CLI

To process a directory of images and save a textured mesh for each one, choose an output directory with `--output-dir`.

```bash
uv run surge-infer path/to/images --output-dir results
```

| Option | Effect |
| --- | --- |
| `--forward-output-area min` | Use the smallest trained resolution for faster inference. |
| `--show-mesh` | Open the reconstructed mesh in a trimesh viewer. |
| `--rerun` | Log predictions to a Rerun viewer. |

Run `uv run surge-infer --help` for all options.

### Output conventions

The CLI creates one folder per image. It saves a textured mesh by default when you select no output or viewer options.

| Flag | File | Contents |
| --- | --- | --- |
| `--save-glb` | `mesh.glb` | Textured mesh |
| `--save-ply` | `point_cloud.ply` | Point cloud with vertex colors |
| `--save-maps` | `image.png` | Input RGB image |
| | `depth_colorized.png` | Colorized depth |
| | `point_map.exr` | Float32 XYZ points with `NaN` for masked pixels |
| | `point_normal_map.png` | Unit surface normals encoded as RGB |
| | `intrinsics.json` | 3 × 3 camera intrinsics matrix |
| | `fov.json` | Horizontal and vertical fields of view in degrees |

**Coordinates.** Point and normal maps use the OpenCV convention (RDF), with +X right, +Y down, and +Z forward.
Meshes and point clouds use RUB, with +X right, +Y up, and +Z backward.

**Normals.** RGB stores `[X, -Y, -Z]` mapped from `[-1, 1]` to `[0, 255]`. Invalid pixels are `[127, 127, 127]`.
Renormalize after decoding if needed.

## Evaluation

Download MoGe's processed evaluation datasets from [Hugging Face](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation) and extract them under `data/eval`.

```bash
mkdir -p data/eval
uv run hf download Ruicheng/monocular-geometry-evaluation \
  --repo-type dataset \
  --local-dir data/eval
unzip 'data/eval/*.zip' -d data/eval
```

Run the full suite from the repository root.

```bash
uv run surge-eval --output eval_output/surge.json
```

We include [official surge-large results](eval_output/surge-large.d9de0808.json) for reference.
To measure local surface accuracy, we compute normals from the predicted and ground-truth point maps.
The [mean angular error](src/surge/evaluation/metrics.py#L97-L117) ($\mathrm{MAE}_{\mathrm{normal}}$) is the average angle between corresponding normals in degrees.

## Training

SurGe uses a [point gradient matching loss](src/surge/training/losses.py#L22) ($\mathcal{L}_{\mathrm{pgm}}$) to learn local surface geometry.
It compares predicted and ground-truth 3D displacements between neighboring pixels after scaling each displacement by inverse depth.

Prepare your training data using [MoGe's data preparation guide](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/docs/train.md#data-preparation).

### Fine-tuning quickstart

The [example config](examples/finetune/config.py) fine-tunes the released surge-large checkpoint on four Virtual KITTI 2 scenes and holds out `Scene06` for validation.
To use your own data, set the training and validation datasets in the config.

From the repository root, download and preprocess the Virtual KITTI 2 images, depth maps, and camera metadata.

```bash
mkdir -p data/raw/virtual_kitti_2
wget -c -P data/raw/virtual_kitti_2 \
  https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar \
  https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_depth.tar \
  https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_textgt.tar.gz
tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_rgb.tar -C data/raw/virtual_kitti_2
tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_depth.tar -C data/raw/virtual_kitti_2
tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_textgt.tar.gz -C data/raw/virtual_kitti_2
uv run examples/finetune/preprocess_virtual_kitti_2.py data/raw/virtual_kitti_2
```

Start fine-tuning in a fresh workspace.

```bash
uv run surge-train examples/finetune/config.py -w workspace/finetune
```

> [!TIP]
> Print the fully resolved config with `uv run cfgx dump --format ruff examples/finetune/config.py`.

### Reproducing the surge-large checkpoint from the paper

> [!NOTE]
> GPT-6.2-Astra extracted this training code from the internal codebase we used to train surge-large.
> We sanity-checked the port and ran automated tests for correctness.
> We haven't yet run the full three-stage recipe with this port, but we plan to do so soon.

Point the [dataset configs](configs/surge-large/data/datasets) at your processed data in MoGe format.
Run the three stages in order, using the same workspace so each stage resumes from the previous checkpoint.

```bash
uv run surge-train configs/surge-large/stage1_base_resolution.py -w workspace/surge-large
uv run surge-train configs/surge-large/stage2_high_resolution.py -w workspace/surge-large
uv run surge-train configs/surge-large/stage3_synthetic_finetune.py -w workspace/surge-large
```

For reference, our internal runs used four 96 GB GH200 GPUs per node.
We measured about 400 ms per step on four nodes at base resolution and 500 ms per step on eight nodes at high resolution.

### Multi-GPU training

Start one `surge-train` process per GPU with your preferred distributed launcher.
Each process selects its GPU using `LOCAL_RANK`.
When `WORLD_SIZE > 1`, SurGe initializes DDP with NCCL using PyTorch's standard rendezvous variables (`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT`).

Gradient accumulation is computed automatically, so `global_batch_size` must be divisible by `WORLD_SIZE * micro_batch_size`.

This example uses four GPUs on a single node.

```bash
uv run torchrun --standalone --nproc-per-node=4 --no-python surge-train \
  configs/surge-large/stage1_base_resolution.py -w workspace/surge-large
```

## Architecture

SurGe uses a DINOv2 encoder and a Neighborhood Attention Decoder (NAD).
The decoder upsamples the image features in four stages and projects them to 3D points.

![SurGe architecture showing the DINOv2 encoder, the four upsampling stages of the decoder, and the attention and feed-forward layers inside each NAD block.](https://github.com/user-attachments/assets/c3823769-bc34-406c-bcf5-b9ee188acfc4)

### Neighborhood Attention Decoder

The [NAD](src/surge/models/modules/heads/nad.py) is implemented as a reusable PyTorch module.
To reuse it outside SurGe, copy it together with the [attention operators](src/surge/ops).

```python
import torch
from surge.models.modules.heads.nad import NAD

nad = NAD(
    dim_in=[1024, None, None, None, None],
    dim_out=[None, None, None, None, 3],
    embed_dim=[1024, 512, 256, 128, 64],
    depth=[3, 3, 3, 3, 3],
).cuda()
features = [torch.rand(1, 1024, 32, 32, device="cuda"), None, None, None, None]

with torch.autocast("cuda", dtype=torch.float16):
    output = nad(features)[-1]  # (1, 3, 512, 512)
```

We recommend FP16 during training.
It is much faster and we saw no degradation compared to FP32 in our tests.
You will likely need `torch.amp.GradScaler` with FP16 training.
BF16 also works, but its lower precision can produce slightly less clean results in the highest-resolution stages.

## License

The **SurGe code** is released under the MIT license.
The **SurGe weights** are released under CC BY-NC 4.0, due to the training datasets used.

## Acknowledgments

We thank the [MoGe](https://github.com/microsoft/moge) project for their open-source code.

## Citation

If you use our work in your research, please use the following BibTeX entry.

```bibtex
@inproceedings{knaebel2026surge,
    title     = {{SurGe}: Improved Surface Geometry in Point Maps},
    author    = {Knaebel, Karim and Martin Garcia, Gonzalo and Schmidt, Christian and Fradlin, Ilya and Nunes, Lucas and de Geus, Daan and Leibe, Bastian},
    year      = 2026,
    booktitle = {Advances in Neural Information Processing Systems},
}
```
