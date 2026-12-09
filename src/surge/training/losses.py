import math

import torch
import utils3d

from surge.utils.alignment import align_points_scale_xyz_shift, align_points_scale_z_shift


def _point_gradient_axis_matching(
    pred_0: torch.Tensor,
    pred_1: torch.Tensor,
    gt_0: torch.Tensor,
    gt_1: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    pred_scale = torch.minimum(pred_0[..., 2], pred_1[..., 2]).clamp_min(1e-6).reciprocal()
    gt_scale = torch.minimum(gt_0[..., 2], gt_1[..., 2]).clamp_min(1e-6).reciprocal()
    loss = ((pred_0 - pred_1) * pred_scale[..., None] - (gt_0 - gt_1) * gt_scale[..., None]).norm(dim=-1)
    return (loss * mask).mean(dim=(-2, -1))


def point_gradient_matching(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    mask: torch.Tensor,
    edge_mask: torch.Tensor | None = None,  # Highly recommended. See depth_occlusion_edge_numpy example below.
) -> torch.Tensor:
    r"""Compute point gradient matching loss :math:`\mathcal{L}_{\mathrm{pgm}}`.

    ``pred_points``: ``(..., H, W, 3)``
    ``gt_points``: ``(..., H, W, 3)``
    ``mask``: ``(..., H, W)``
    ``edge_mask``: ``(..., H, W)``, occlusion boundaries excluded from the loss
    Returns: ``(...)``

    Example::

        # Inside dataloader
        mask = np.isfinite(depth)
        edge_mask = depth_occlusion_edge_numpy(depth, mask=mask, thickness=2, tol=0.01)

        # In the training step, after collation
        loss = point_gradient_matching(pred_points, gt_points, mask, edge_mask=edge_mask)
    """
    gt_points = torch.where(mask[..., None], gt_points, 1)

    if edge_mask is not None:
        mask = mask & ~edge_mask

    loss_y = _point_gradient_axis_matching(
        pred_points[..., :-1, :, :],
        pred_points[..., 1:, :, :],
        gt_points[..., :-1, :, :],
        gt_points[..., 1:, :, :],
        mask[..., :-1, :] & mask[..., 1:, :],
    )
    loss_x = _point_gradient_axis_matching(
        pred_points[..., :, :-1, :],
        pred_points[..., :, 1:, :],
        gt_points[..., :, :-1, :],
        gt_points[..., :, 1:, :],
        mask[..., :, :-1] & mask[..., :, 1:],
    )
    return (loss_x + loss_y) / 2


def _weighted_mean(x: torch.Tensor, mask: torch.Tensor, *, keepdim=False) -> torch.Tensor:
    weight = mask.to(x.dtype)
    return (x * weight).mean(dim=(-2, -1), keepdim=keepdim) / weight.mean(dim=(-2, -1), keepdim=keepdim).add(1e-7)


# Based on MoGe's global point loss.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/train/losses.py#L89-L145
def affine_invariant_global_loss(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    mask: torch.Tensor,
    align_resolution: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_lr, gt_lr, mask_lr = utils3d.pt.masked_nearest_resize(
        pred_points, gt_points, mask=mask, size=(align_resolution, align_resolution)
    )
    scale, shift = align_points_scale_z_shift(
        pred_lr.flatten(-3, -2),
        gt_lr.flatten(-3, -2),
        mask_lr.flatten(-2) / gt_lr[..., 2].flatten(-2).clamp_min(1e-2),
        trunc=1.0,
    )
    valid = scale > 0
    scale = torch.where(valid, scale, 0)
    shift = torch.where(valid[..., None], shift, 0)
    aligned = scale[..., None, None, None] * pred_points + shift[..., None, None, :]
    weight = (valid[..., None, None] & mask).float() / gt_points[..., 2].clamp_min(1e-5)
    weight = weight.clamp_max(10 * _weighted_mean(weight, mask, keepdim=True))
    return ((aligned - gt_points).abs() * weight[..., None]).mean(dim=-1).mean(dim=(-2, -1)), scale


def _anchor_sampling_weight(
    points: torch.Tensor, mask: torch.Tensor, radius_2d: int, radius_3d: torch.Tensor, num_test: int = 64
) -> torch.Tensor:
    """Favor anchors with fewer nearby points inside the patch radius."""
    height, width = points.shape[-3:-1]

    pixel_i, pixel_j = torch.meshgrid(
        torch.arange(height, device=points.device), torch.arange(width, device=points.device), indexing="ij"
    )

    test_delta_i = torch.randint(-radius_2d, radius_2d + 1, (height, width, num_test), device=points.device)
    test_delta_j = torch.randint(-radius_2d, radius_2d + 1, (height, width, num_test), device=points.device)
    test_i, test_j = pixel_i[..., None] + test_delta_i, pixel_j[..., None] + test_delta_j  # [height, width, num_test]
    test_mask = (test_i >= 0) & (test_i < height) & (test_j >= 0) & (test_j < width)  # [height, width, num_test]
    test_i, test_j = test_i.clamp(0, height - 1), test_j.clamp(0, width - 1)  # [height, width, num_test]
    test_mask = test_mask & mask[..., test_i, test_j]  # [..., height, width, num_test]
    test_points = points[..., test_i, test_j, :]  # [..., height, width, num_test, 3]
    test_dist = (test_points - points[..., None, :]).norm(dim=-1)  # [..., height, width, num_test]

    weight = 1 / ((test_dist <= radius_3d[..., None]) & test_mask).float().sum(dim=-1).clamp_min(1)
    weight = torch.where(mask, weight, 0)
    weight = weight / weight.sum(dim=(-2, -1), keepdim=True).add(1e-7)  # [..., height, width]
    return weight


# Based on MoGe's local point loss.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/train/losses.py#L160-L281
def affine_invariant_local_loss(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    mask: torch.Tensor,
    focal: torch.Tensor,
    global_scale: torch.Tensor,
    level: int,
    align_resolution: int,
    num_patches: int,
) -> torch.Tensor:
    device = pred_points.device
    *batch_shape, height, width, _ = pred_points.shape
    batch_size = math.prod(batch_shape)

    pred_points, gt_points, mask, focal, global_scale = (
        pred_points.reshape(-1, height, width, 3),
        gt_points.reshape(-1, height, width, 3),
        mask.reshape(-1, height, width),
        focal.reshape(-1),
        global_scale.reshape(-1),
    )

    # Sample patch anchor points indices [num_total_patches]
    radius_2d = math.ceil(0.5 / level * (height**2 + width**2) ** 0.5)
    radius_3d = 0.5 / level / focal[:, None, None] * gt_points[..., 2]
    anchor_sampling_weights = _anchor_sampling_weight(gt_points, mask, radius_2d, radius_3d)
    random_selection = torch.multinomial(
        anchor_sampling_weights.reshape(batch_size, height * width),
        num_patches,
        replacement=True,
    )
    patch_batch_idx = torch.arange(batch_size, device=device)[:, None].expand_as(random_selection).reshape(-1)
    patch_anchor_i = random_selection.div(width, rounding_mode="floor").reshape(-1)
    patch_anchor_j = random_selection.remainder(width).reshape(-1)

    # Get patch indices [num_total_patches, patch_h, patch_w]
    patch_i, patch_j = torch.meshgrid(
        torch.arange(-radius_2d, radius_2d + 1, device=device),
        torch.arange(-radius_2d, radius_2d + 1, device=device),
        indexing="ij",
    )
    patch_i, patch_j = patch_i + patch_anchor_i[:, None, None], patch_j + patch_anchor_j[:, None, None]
    patch_mask = (patch_i >= 0) & (patch_i < height) & (patch_j >= 0) & (patch_j < width)
    patch_i, patch_j = patch_i.clamp(0, height - 1), patch_j.clamp(0, width - 1)

    # Get patch mask and gt patch points
    gt_patch_anchor_points = gt_points[patch_batch_idx, patch_anchor_i, patch_anchor_j]
    gt_patch_radius_3d = 0.5 / level / focal[patch_batch_idx] * gt_patch_anchor_points[:, 2]
    gt_patch_points = gt_points[patch_batch_idx[:, None, None], patch_i, patch_j]
    gt_patch_dist = (gt_patch_points - gt_patch_anchor_points[:, None, None, :]).norm(dim=-1)
    patch_mask &= mask[patch_batch_idx[:, None, None], patch_i, patch_j]
    patch_mask &= gt_patch_dist <= gt_patch_radius_3d[:, None, None]

    # Pick only non-empty patches
    MINIMUM_POINTS_PER_PATCH = 32
    nonempty = torch.where(patch_mask.sum(dim=(-2, -1)) >= MINIMUM_POINTS_PER_PATCH)
    if nonempty[0].numel() == 0:
        return pred_points.new_zeros(batch_shape)

    # Finalize all patch variables
    patch_batch_idx, patch_i, patch_j = patch_batch_idx[nonempty], patch_i[nonempty], patch_j[nonempty]
    patch_mask = patch_mask[nonempty]  # [num_nonempty_patches, patch_h, patch_w]
    gt_patch_points = gt_patch_points[nonempty]  # [num_nonempty_patches, patch_h, patch_w, 3]
    gt_patch_radius_3d = gt_patch_radius_3d[nonempty]  # [num_nonempty_patches]
    pred_patch_points = pred_points[patch_batch_idx[:, None, None], patch_i, patch_j]

    # Align patch points
    pred_patch_points_lr, gt_patch_points_lr, patch_lr_mask = utils3d.pt.masked_nearest_resize(
        pred_patch_points, gt_patch_points, mask=patch_mask, size=(align_resolution, align_resolution)
    )
    local_scale, local_shift = align_points_scale_xyz_shift(
        pred_patch_points_lr.flatten(-3, -2),
        gt_patch_points_lr.flatten(-3, -2),
        patch_lr_mask.flatten(-2) / gt_patch_radius_3d[:, None].add(1e-7),
        trunc=1.0,
    )
    global_scale_per_patch = global_scale[patch_batch_idx]
    global_valid = global_scale_per_patch > 0
    scale_ratio = local_scale / torch.where(global_valid, global_scale_per_patch, 1)
    patch_valid = global_valid & (scale_ratio > 0.1) & (scale_ratio < 10)
    local_scale, local_shift = (
        torch.where(patch_valid, local_scale, 0),
        torch.where(patch_valid[:, None], local_shift, 0),
    )
    patch_mask &= patch_valid[:, None, None]

    pred_patch_points = (
        local_scale[:, None, None, None] * pred_patch_points + local_shift[:, None, None, :]
    )  # [num_patches_nonempty, patch_h, patch_w, 3]

    mean_depth = _weighted_mean(gt_points[..., 2].add(1e-7).reciprocal(), mask).add(1e-7).reciprocal()
    patch_weight = patch_mask.float() / gt_patch_points[..., 2].clamp_min(0.1 * mean_depth[patch_batch_idx, None, None])
    loss = ((pred_patch_points - gt_patch_points).abs() * patch_weight[..., None]).mean(dim=(-3, -2, -1))
    return (loss.new_zeros(batch_size).scatter_add_(0, patch_batch_idx, loss) / num_patches).reshape(batch_shape)
