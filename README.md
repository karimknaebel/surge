# 🌊 SurGe: Improved Surface Geometry in Point Maps

[[`Paper`](https://karimknaebel.com/papers/surge.pdf)] [[`arXiv`](https://arxiv.org/abs/2605.31577)] [[`Project Page`](http://vision.rwth-aachen.de/surge)] [[`Weights`](https://huggingface.co/karimknaebel/surge-large/tree/main)] [[`Demo`](https://huggingface.co/spaces/karimknaebel/surge)] [[`BibTeX`](#-Citation)]

<table><tr><td><img width="2280" height="1182" alt="architecture" src="https://github.com/user-attachments/assets/c3823769-bc34-406c-bcf5-b9ee188acfc4" /></td></tr></table>

## 📢 News

- 2026-12-28: Added [standalone Swift and Metal inference](apple/README.md) for macOS and iOS.
- 2026-12-10: Training code released.
- 2026-11-09: Replaced NATTEN with [custom Triton and Metal kernels](src/surge/ops) for Neighborhood Attention.
- 2026-09-25: Accepted to [NeurIPS 2026](https://neurips.cc/Conferences/2026).
- 2026-08-21: Evaluation code released.
- 2026-06-01: arXiv v1, inference code, weights, and demo released.

## Installation

### From a local clone

Clone the repository:

```bash
git clone https://github.com/karimknaebel/surge
cd surge
```

Install the dependencies for inference, evaluation, and training:

```bash
uv sync --all-extras
```

This creates a virtual environment in `.venv/`.
Run commands with `uv run` (e.g., `uv run surge-infer ...`), or just activate it as usual with `source .venv/bin/activate`.

Alternatively, with pip: `pip install -e ".[cli,eval,train]"`

### As a library

Use SurGe in an existing project:

```bash
uv add git+https://github.com/karimknaebel/surge
```

Alternatively, with pip: `pip install git+https://github.com/karimknaebel/surge`

## Usage

### Python API

SurGe expects image tensors in `BCHW` format with unnormalized RGB values in `[0, 1]`.
Do not apply ImageNet normalization or similar preprocessing.

```python
import torch
from surge import SurGe

model = SurGe.from_pretrained("karimknaebel/surge-large").cuda()
image = torch.rand(1, 3, 518, 518, device="cuda")

with torch.autocast("cuda", dtype=torch.float16):
    result = model.infer(image)
points = result["points"]  # (B, H, W, 3)
depth = result["depth"]  # (B, H, W)
intrinsics = result["intrinsics"]  # (B, 3, 3)
```

### 🚀 Inference CLI

Run inference on an image or a directory of images:

```
uv run surge-infer path/to/image.jpg --output-dir output
```

By default, the Inference CLI writes `mesh.glb` for each input image.
Add output flags as needed:

```
uv run surge-infer path/to/images --save-maps --save-glb --save-ply
```

Use `--forward-output-area min` for faster inference or `surge-infer --help` for all options.
For interactive viewing, use `--show-mesh` to open the reconstructed mesh with trimesh, or `--rerun` to log the inference results to a Rerun viewer.

For inference on macOS and iOS without Python or PyTorch, see the [Swift package and Mac CLI](apple/README.md).

### 🖥️ Gradio App

Try the [hosted demo](https://huggingface.co/spaces/karimknaebel/surge) or [run the demo with your local SurGe checkout](https://huggingface.co/spaces/karimknaebel/surge/blob/main/README.md#use-a-local-surge-checkout).

### 📊 Evaluation

Download MoGe's processed evaluation datasets from [Hugging Face](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation) and extract them under `data/eval`:

```bash
mkdir -p data/eval
uv run hf download Ruicheng/monocular-geometry-evaluation \
  --repo-type dataset \
  --local-dir data/eval
unzip 'data/eval/*.zip' -d data/eval
```

Run the full suite from the repository root:

```bash
uv run surge-eval --output eval_output/surge.json
```

We include [official surge-large results](eval_output/surge-large.d9de0808.json) for reference.

### Training

Prepare your training data using [MoGe's data preparation guide](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/docs/train.md#data-preparation).

#### Fine-tuning quickstart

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

#### Reproducing the surge-large checkpoint from the paper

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

#### Multi-GPU training

Start one `surge-train` process per GPU with your preferred distributed launcher.
Each process selects its GPU using `LOCAL_RANK`.
When `WORLD_SIZE > 1`, SurGe initializes DDP with NCCL using PyTorch's standard rendezvous variables (`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT`).

Gradient accumulation is computed automatically, so `global_batch_size` must be divisible by `WORLD_SIZE * micro_batch_size`.

For example, on one node with four GPUs:

```bash
uv run torchrun --standalone --nproc-per-node=4 --no-python surge-train \
  configs/surge-large/stage1_base_resolution.py -w workspace/surge-large
```

### Output Conventions

Coordinate frames:

- `point_map.exr` and `point_normal_map.png`: RDF (OpenCV); `+X` right, `+Y` down, `+Z` forward.
- `mesh.glb` and `point_cloud.ply`: RUB; `+X` right, `+Y` up, `+Z` backward.

File formats:

- `depth_colorized.png`: colorized depth visualization.
- `point_map.exr`: float32 XYZ points.
  Masked pixels are `NaN`.
- `point_normal_map.png`: unit normals.
  RGB stores `[X, -Y, -Z]` mapped from `[-1, 1]` to `[0, 255]`; invalid pixels are `[127, 127, 127]`.
  Renormalize after decoding if needed.
- `intrinsics.json`: camera intrinsics as a 3×3 JSON array.
- `fov.json`: horizontal and vertical fields of view in degrees.

## 🧩 Neighborhood Attention Decoder (NAD) Module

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

## 🧩 Point Gradient Matching ($\mathcal{L}_{\mathrm{pgm}}$)

See the [point gradient matching loss](src/surge/training/losses.py#L22) used to train SurGe.

## 🧩 Point Map Normal Mean Angular Error ($\mathrm{MAE}_{\mathrm{normal}}$)

The [normal mean angular error metric](src/surge/evaluation/metrics.py#L97-L117) used to evaluate surface normals is included in the evaluation code.

## ⚖️ License

The **SurGe code** is released under the MIT license.
The **SurGe weights** are released under CC BY-NC 4.0, due to the training datasets used.

## 🙏 Acknowledgments

We thank the [MoGe](https://github.com/microsoft/moge) project for their open-source code.

## 🎓 Citation

If you use our work in your research, please use the following BibTeX entry.

```bibtex
@inproceedings{knaebel2026surge,
    title     = {{SurGe}: Improved Surface Geometry in Point Maps},
    author    = {Knaebel, Karim and Martin Garcia, Gonzalo and Schmidt, Christian and Fradlin, Ilya and Nunes, Lucas and de Geus, Daan and Leibe, Bastian},
    year      = 2026,
    booktitle = {Advances in Neural Information Processing Systems},
}
```
