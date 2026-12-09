"""Convert Virtual KITTI 2 RGB, depth, and camera intrinsics to MoGe format.

Run these commands from the SurGe repository root to download and extract the three archives:

    mkdir -p data/raw/virtual_kitti_2
    wget -c -P data/raw/virtual_kitti_2 https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar
    wget -c -P data/raw/virtual_kitti_2 https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_depth.tar
    wget -c -P data/raw/virtual_kitti_2 https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_textgt.tar.gz
    tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_rgb.tar -C data/raw/virtual_kitti_2
    tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_depth.tar -C data/raw/virtual_kitti_2
    tar -xf data/raw/virtual_kitti_2/vkitti_2.0.3_textgt.tar.gz -C data/raw/virtual_kitti_2
"""

import argparse
import json
import shutil
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from surge.utils.io import write_depth


def convert_frame(sequence: Path, output_dir: Path, calibration: np.ndarray) -> Path:
    frame_id, camera_id, fx, fy, cx, cy = calibration
    frame = f"{int(frame_id):05d}"
    camera = f"Camera_{int(camera_id)}"
    sample = Path(sequence.parent.name, sequence.name, camera, frame)
    out = output_dir / sample
    out.mkdir(parents=True, exist_ok=True)

    with Image.open(sequence / "frames" / "depth" / camera / f"depth_{frame}.png") as image:
        depth_cm = np.array(image)
    depth = depth_cm.astype(np.float32) / 100
    depth[depth_cm == 0] = np.nan
    depth[depth_cm == 65_535] = np.inf  # Sky saturates at the renderer's far plane.
    write_depth(out / "depth.png", depth)
    shutil.copyfile(sequence / "frames" / "rgb" / camera / f"rgb_{frame}.jpg", out / "image.jpg")

    height, width = depth.shape
    # Virtual KITTI uses integer pixel centers. MoGe normalizes from the image edges.
    intrinsics = [[fx / width, 0, (cx + 0.5) / width], [0, fy / height, (cy + 0.5) / height], [0, 0, 1]]
    (out / "meta.json").write_text(json.dumps({"intrinsics": intrinsics}), encoding="utf-8")
    return sample


def write_index(path: Path, samples: Iterable[Path]):
    path.write_text("".join(f"{sample.as_posix()}\n" for sample in sorted(samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Extracted raw dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/virtual_kitti_2"))
    args = parser.parse_args()

    sequences = sorted(path.parent for path in args.root.glob("Scene*/*/intrinsic.txt"))
    if not sequences:
        parser.error(f"No Scene*/*/intrinsic.txt files found under {args.root}")
    samples = []
    with ThreadPoolExecutor() as pool:
        for sequence in tqdm(sequences, unit="sequence"):
            calibrations = np.loadtxt(sequence / "intrinsic.txt", skiprows=1, ndmin=2)
            samples.extend(pool.map(partial(convert_frame, sequence, args.output_dir), calibrations))
    write_index(args.output_dir / ".index.txt", samples)
    write_index(args.output_dir / ".train.txt", (s for s in samples if s.parts[0] != "Scene06"))
    write_index(args.output_dir / ".val.txt", (s for s in samples if s.parts[0] == "Scene06"))


if __name__ == "__main__":
    main()
