import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import utils3d

from surge.utils.io import read_cv2, read_image


@pytest.mark.skipif(sys.platform != "darwin" or not os.getenv("SURGE_WEIGHTS"), reason="requires Mac and SURGE_WEIGHTS")
def test_apple_maps(tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    from surge.utils.vis import colorize_depth, colorize_normal

    images = tmp_path / "input"
    (images / "nested").mkdir(parents=True)
    y, x = np.indices((160, 240))
    rgb = np.stack((x, y, ((x // 32 + y // 32) % 2) * 255), axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(images / "nested" / "example.PNG")
    output = tmp_path / "maps"
    subprocess.run(
        [
            "swift",
            "run",
            "-c",
            "release",
            "surge-infer",
            str(images),
            "--save-maps",
            "--output-dir",
            str(output),
            "--forward-output-area",
            "min",
            "--fov-x",
            "60",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    maps = output / "nested" / "example"
    np.testing.assert_array_equal(read_image(maps / "image.png"), rgb)
    points = read_cv2(maps / "point_map.exr", -1)[..., ::-1]
    assert points.dtype == np.float32 and points.shape == rgb.shape
    depth = points[..., 2]
    intrinsics = np.array(json.loads((maps / "intrinsics.json").read_text()))
    assert json.loads((maps / "fov.json").read_text())["fov_x"] == pytest.approx(60)
    np.testing.assert_allclose(points, utils3d.np.depth_map_to_point_map(depth, intrinsics), atol=1e-5)
    mask = np.isfinite(depth)
    normals, valid = utils3d.np.point_map_to_normal_map(points, mask=mask)
    np.testing.assert_allclose(read_image(maps / "point_normal_map.png"), colorize_normal(normals, valid), atol=1)
    np.testing.assert_allclose(read_image(maps / "depth_colorized.png"), colorize_depth(depth, mask), atol=1)
