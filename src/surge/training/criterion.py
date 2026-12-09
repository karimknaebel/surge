import torch
import utils3d
from specbuild import REGISTRY

from .losses import affine_invariant_global_loss, affine_invariant_local_loss, point_gradient_matching


@REGISTRY.register()
def surge_criterion(prediction, batch):
    with torch.autocast(prediction.device.type, enabled=False):
        mask = batch["depth_mask"]
        intrinsics = batch["intrinsics"]
        points = utils3d.pt.depth_map_to_point_map(batch["depth"].double(), intrinsics=intrinsics.double()).float()
        points = torch.where(mask[..., None], points, 1)
        focal = torch.rsqrt(intrinsics[:, 0, 0].reciprocal().square() + intrinsics[:, 1, 1].reciprocal().square())
        global_loss, scale = affine_invariant_global_loss(prediction, points, mask, align_resolution=32)
        losses = []
        terms = {"global": list(global_loss.unbind())}
        levels = {
            "synthetic": (4, 16, 64),
            "sfm": (4, 16),
            "lidar": (4,),
            "kinect": (),
        }
        for i, label in enumerate(batch["label_type"]):
            loss = global_loss[i]
            for level in levels[label]:
                patch = affine_invariant_local_loss(
                    prediction[i],
                    points[i],
                    mask[i],
                    focal[i],
                    scale[i],
                    level=level,
                    align_resolution={4: 16, 16: 8, 64: 4}[level],
                    num_patches=level**2,
                )
                terms.setdefault(f"patch_{level}", []).append(patch)
                loss = loss + patch
            if label == "synthetic":
                gradient = point_gradient_matching(prediction[i], points[i], mask[i], batch["edge_mask"][i])
                terms.setdefault("gradient", []).append(gradient)
                loss = loss + 10 * gradient
            losses.append(loss)
    means = torch.stack([torch.stack(values).mean() for values in terms.values()])
    return torch.stack(losses).mean(), dict(zip(terms, means.detach().tolist()))
