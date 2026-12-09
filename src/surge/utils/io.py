import json
import os
from pathlib import Path
from typing import IO

import cv2
import numpy as np
from PIL import Image, PngImagePlugin


def read_cv2(path: str | os.PathLike | IO[bytes], flags: int) -> np.ndarray:
    if isinstance(path, (str, os.PathLike)):
        data = Path(path).read_bytes()
    else:
        data = path.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags)


# Based on MoGe's RGB image reader.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/io.py#L66-L75
def read_image(path: str | os.PathLike | IO[bytes]) -> np.ndarray:
    return cv2.cvtColor(read_cv2(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# Based on MoGe's depth reader.
# https://github.com/microsoft/MoGe/blob/07444410f1e33f402353b99d6ccd26bd31e469e8/moge/utils/io.py#L89-L109
def read_depth(path: str | os.PathLike | IO) -> np.ndarray:
    """Decode a MoGe logarithmic 16-bit depth PNG."""
    with Image.open(path) as image:
        near = float(image.info["near"])
        far = float(image.info["far"])
        unit = float(image.info.get("unit", 1.0))
        codes = np.asarray(image, dtype=np.uint16)

    def decode(values):
        fraction = (values.astype(np.float32) - 1) / 65533
        depth = near ** (1 - fraction) * far**fraction
        if unit != 1.0:
            depth *= unit
        depth[values == 0] = np.nan
        depth[values == 65535] = np.inf
        return depth

    if codes.size <= 65536:
        return decode(codes)
    return decode(np.arange(65536, dtype=np.uint16))[codes]


# Based on MoGe's logarithmic depth PNG encoding.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/io.py#L112-L150
def write_depth(path: str | os.PathLike, depth: np.ndarray):
    depth = depth.astype(np.float32, copy=False)
    finite = np.isfinite(depth)
    codes = np.zeros(depth.shape, dtype=np.uint16)
    if finite.any():
        values = depth[finite]
        near = max(values.min(), 1e-5)
        far = max(near * 1.1, min(values.max(), near * 1e5))
        fraction = np.log(values.clip(near, far) / near) / np.log(far / near)
        codes[finite] = 1 + np.round(fraction.clip(0, 1) * 65533).astype(np.uint16)
    else:
        near = far = 1
    codes[np.isinf(depth)] = 65535
    info = PngImagePlugin.PngInfo()
    info.add_text("near", str(near))
    info.add_text("far", str(far))
    Image.fromarray(codes).save(path, pnginfo=info, compress_level=7)


# Based on MoGe's normal reader.
# https://github.com/microsoft/MoGe/blob/07444410f1e33f402353b99d6ccd26bd31e469e8/moge/utils/io.py#L198-L211
def read_normal(path: str | os.PathLike | IO) -> np.ndarray:
    """
    Read a normal image, return float32 normal array of shape (H, W, 3).
    """
    normal = cv2.cvtColor(read_cv2(path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    mask_nan = np.all(normal == 0, axis=-1)
    normal = (normal.astype(np.float32) / 65535 - 0.5) * [2.0, -2.0, -2.0]
    normal = normal / (
        np.sqrt(np.square(normal[..., 0]) + np.square(normal[..., 1]) + np.square(normal[..., 2])) + 1e-12
    )[..., np.newaxis]  # fmt: skip
    normal[mask_nan] = np.nan
    return normal


# Based on MoGe's segmentation reader.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/io.py#L153-L172
def read_segmentation(path: str | os.PathLike | IO) -> tuple[np.ndarray, dict[str, int] | None]:
    with Image.open(path) as image:
        labels = json.loads(image.info["labels"]) if "labels" in image.info else None
        return np.array(image), labels


def read_index(path: str | os.PathLike | IO[str]) -> list[str]:
    if isinstance(path, (str, os.PathLike)):
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = path.read()
    return text.splitlines()


def read_meta(path: str | os.PathLike | IO) -> dict:
    if isinstance(path, (str, os.PathLike)):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return json.load(path)


# Based on MoGe's GLB export.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/io.py#L18-L43
def save_glb(
    save_path: str | os.PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_uvs: np.ndarray,
    texture: np.ndarray,
    vertex_normals: np.ndarray | None = None,
):
    import trimesh
    import trimesh.visual

    trimesh.Trimesh(
        vertices=vertices,
        vertex_normals=vertex_normals,
        faces=faces,
        visual=trimesh.visual.texture.TextureVisuals(
            uv=vertex_uvs,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(texture), metallicFactor=0.5, roughnessFactor=1.0
            ),
        ),
        process=False,
    ).export(save_path)


# Based on MoGe's PLY export.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/io.py#L46-L63
def save_ply(
    save_path: str | os.PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray,
    vertex_normals: np.ndarray | None = None,
):
    import trimesh

    trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_colors=vertex_colors, vertex_normals=vertex_normals, process=False
    ).export(save_path)
