from functools import partial

import cv2
import numpy as np


# Based on MoGe's depth occlusion edge detector.
# https://github.com/microsoft/MoGe/blob/07444410f1e33f402353b99d6ccd26bd31e469e8/moge/utils/geometry_numpy.py#L146-L161
def depth_occlusion_edge_numpy(depth: np.ndarray, mask: np.ndarray, thickness: int = 1, tol: float = 0.1):
    """Detect occlusion edges from nearby foreground and background disparities.

    At thickness=2, tol=0.01 this ran ~7–12× faster on 4K frames than
    `utils3d.np.depth_map_edge(depth, mask=mask, kernel_size=5, ltol=0.01)`.
    The differences from utils3d are small and unlikely to matter in practice. We intentionally
    count only observed pixels at borders (utils3d repeats the border) and use a symmetric
    disparity ratio (foreground cutoff 1 + tol vs. 1 / (1 - tol), relative to the local mean).
    Sums can also round differently. Only ~0.012% of finite pixels differed across 48 sampled frames.
    """
    if tol <= 0:
        raise ValueError("tol must be positive")
    kernel_size = 2 * thickness + 1
    disp = np.zeros_like(depth, dtype=np.result_type(depth.dtype, np.float32))
    np.divide(1, depth, out=disp, where=mask)
    # Sum locally so extreme disparities only affect windows that contain them.
    weights = np.ones(kernel_size, dtype=disp.dtype)
    disp_mean = cv2.sepFilter2D(disp, -1, weights, weights, borderType=cv2.BORDER_CONSTANT)
    valid_count = cv2.boxFilter(
        mask.astype(np.uint8),
        cv2.CV_8U if kernel_size**2 <= 255 else cv2.CV_32S,
        (kernel_size, kernel_size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    np.divide(disp_mean, valid_count, out=disp_mean, where=mask)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    foreground = cv2.dilate((mask & (disp > (1 + tol) * disp_mean)).view(np.uint8), kernel)
    background = cv2.dilate((mask & (disp_mean > (1 + tol) * disp)).view(np.uint8), kernel)
    return (foreground & background).view(bool)


# Based on MoGe's focal and shift solver.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/geometry_numpy.py#L82-L99
def solve_optimal_focal_shift(uv: np.ndarray, xyz: np.ndarray):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift and focal"
    from scipy.optimize import least_squares

    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv: np.ndarray, xy: np.ndarray, z: np.ndarray, shift: np.ndarray):
        xy_proj = xy / (z + shift)[:, None]
        f = (xy_proj * uv).sum() / np.square(xy_proj).sum()
        err = (f * xy_proj - uv).ravel()
        return err

    solution = least_squares(partial(fn, uv, xy, z), x0=0, ftol=1e-3, method="lm")
    optim_shift = solution["x"].squeeze().astype(np.float32)

    xy_proj = xy / (z + optim_shift)[:, None]
    optim_focal = (xy_proj * uv).sum() / np.square(xy_proj).sum()

    return optim_shift, optim_focal


# Based on MoGe's fixed-focal shift solver.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/geometry_numpy.py#L102-L115
def solve_optimal_shift(uv: np.ndarray, xyz: np.ndarray, focal: float):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift"
    from scipy.optimize import least_squares

    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv: np.ndarray, xy: np.ndarray, z: np.ndarray, shift: np.ndarray):
        xy_proj = xy / (z + shift)[:, None]
        err = (focal * xy_proj - uv).ravel()
        return err

    solution = least_squares(partial(fn, uv, xy, z), x0=0, ftol=1e-3, method="lm")
    optim_shift = solution["x"].squeeze().astype(np.float32)

    return optim_shift


# Based on MoGe's 3D vector norm.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/geometry_numpy.py#L144-L146
def norm3d(x: np.ndarray) -> np.ndarray:
    "Faster `np.linalg.norm(x, axis=-1)` for 3D vectors"
    return np.sqrt(np.square(x[..., 0]) + np.square(x[..., 1]) + np.square(x[..., 2]))
