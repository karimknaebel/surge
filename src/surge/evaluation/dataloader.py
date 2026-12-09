# Based on MoGe's evaluation loader. SurGe adds indexed-tar reads, batching, and rank sharding.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/test/dataloader.py#L142-L249

import math
import os
from pathlib import Path
from typing import Any

import cv2
import itar
import numpy as np
import pipeline
import torch
import utils3d
from PIL import Image

from surge.utils.geometry_numpy import depth_occlusion_edge_numpy, norm3d
from surge.utils.io import read_cv2, read_depth, read_image, read_index, read_meta, read_normal, read_segmentation


class EvalDataLoaderPipeline:
    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        label_type: str | None = None,
        treat_nan_as_finite: bool = False,
        index: str | os.PathLike | list[str] = ".index.txt",
        depth: str = "depth.png",
        drop_max_depth: float = 1000.0,
        segmentation: str | None = None,
        normal: str | None = None,
        local_mask: str | None = None,
        local_segmentation: str | None = None,
        max_segments: int = 100,
        min_seg_area: int = 1000,
        depth_unit: float | None = None,
        has_sharp_boundary=False,
        has_clean_normal=False,
        subset: int | None = None,
        image: str = "image.jpg",
        batch_size: int | None = None,
        world_size: int | None = None,  # see also torch's `DistributedSampler`
        rank: int | None = None,  # see also torch's `DistributedSampler`
        split: str | None = None,
    ):
        num_load_workers = int(os.environ.get("SURGE_NUM_LOAD_WORKERS", "4"))
        num_process_workers = int(os.environ.get("SURGE_NUM_PROCESS_WORKERS", "8"))

        if split is not None:
            index = split
        filenames = index if isinstance(index, list) else read_index(Path(path, index))
        filenames = filenames[::subset]
        if world_size is not None:
            # multiple processes, see also torch's `DistributedSampler`
            assert rank is not None, "world_size and rank must be set together"
            filenames = self._split_data(filenames, world_size, rank)
        self.width = width
        self.height = height
        self.drop_max_depth = drop_max_depth
        self.path = Path(path)
        self.filenames = filenames
        self.depth_file = depth
        self.segmentation_file = segmentation
        self.normal_file = normal
        self.local_mask_file = local_mask
        self.local_segmentation_file = local_segmentation
        self.max_segments = max_segments
        self.min_seg_area = min_seg_area
        self.depth_unit = depth_unit
        self.has_sharp_boundary = has_sharp_boundary
        self.has_clean_normal = has_clean_normal
        self.label_type = label_type
        self.treat_nan_as_finite = treat_nan_as_finite
        self.image = image
        self.batch_size = batch_size

        if (indexed_tar_path := Path(path, "data.itar")).exists():
            self.indexed_tar = itar.open(indexed_tar_path)
            self.open_fn = lambda path: self.indexed_tar.file(str(path.relative_to(indexed_tar_path.parent)))
            self.exists_fn = lambda path: str(path.relative_to(indexed_tar_path.parent)) in self.indexed_tar
        else:
            self.open_fn = lambda path: path
            self.exists_fn = lambda path: path.exists()

        self.pipeline = pipeline.Sequential(
            [
                node
                for node in [
                    self._batch_generator if self.batch_size else self._generator,
                    pipeline.Unbatch() if self.batch_size else None,
                    pipeline.Parallel([self._load_instance] * num_load_workers),
                    pipeline.Parallel([self._process_instance] * num_process_workers),
                    pipeline.Batch(self.batch_size) if self.batch_size else None,
                    self._collate_batch if self.batch_size else None,
                    pipeline.Buffer(4),
                ]
                if node is not None
            ],
        )

    @staticmethod
    def _split_data(data, world_size, rank):
        total_size = len(data)
        per_process = total_size // world_size
        remainder = total_size % world_size

        # Compute start and end indices for this rank
        if rank < remainder:
            start = rank * (per_process + 1)
            end = start + (per_process + 1)
        else:
            start = rank * per_process + remainder
            end = start + per_process

        return data[start:end]

    def __len__(self):
        return math.ceil(len(self.filenames) / (self.batch_size or 1))

    def _generator(self):
        yield from range(len(self))

    def _batch_generator(self):
        for idx in range(0, len(self.filenames), self.batch_size):
            # in the last batch, some indices may be out of range, but they will be set to None later
            yield list(range(idx, idx + self.batch_size))

    def _load_instance(self, idx):
        if idx >= len(self.filenames):
            return None

        path = self.path.joinpath(self.filenames[idx])

        instance = {
            "filename": self.filenames[idx],
            "width": self.width,
            "height": self.height,
            "label_type": self.label_type,
        }
        instance["image"] = read_image(self.open_fn(Path(path, self.image)))

        depth = read_depth(
            self.open_fn(Path(path, self.depth_file))
        )  # ignore depth unit from depth file, use config instead
        instance.update(
            {
                "depth": np.nan_to_num(depth, nan=1, posinf=1, neginf=1),
                "depth_mask": np.isfinite(depth),
                "depth_mask_inf": np.isinf(depth),
            }
        )

        if self.segmentation_file is not None:
            segmentation_mask, segmentation_labels = read_segmentation(self.open_fn(Path(path, self.segmentation_file)))
            if segmentation_labels is None:
                # SAM-style id maps (sam_segmentation*.png) carry no PNG `labels`
                # metadata. Synthesize one entry per non-zero id so the downstream
                # label filtering in _process_instance still works.
                segmentation_labels = {f"{int(i):05d}": int(i) for i in np.unique(segmentation_mask) if i > 0}
            instance.update(
                {
                    "segmentation_mask": segmentation_mask,
                    "segmentation_labels": segmentation_labels,
                }
            )

        meta = read_meta(self.open_fn(Path(path, "meta.json")))
        instance["intrinsics"] = np.array(meta["intrinsics"], dtype=np.float32)

        if self.normal_file is not None:
            normal = read_normal(self.open_fn(Path(path, self.normal_file)))
            # `read_normal` marks invalid pixels with NaN, so derive the mask
            # before scrubbing them.
            normal_mask = np.isfinite(normal).all(axis=-1)
            normal = np.nan_to_num(normal, nan=0, posinf=0, neginf=0)
            instance.update(
                {
                    "normal": normal,
                    "normal_mask": normal_mask,
                }
            )

        if self.local_mask_file is not None:
            local_mask_path = Path(path, self.local_mask_file)
            if self.exists_fn(local_mask_path):
                local_mask = read_cv2(self.open_fn(local_mask_path), cv2.IMREAD_GRAYSCALE)
                instance["local_mask"] = local_mask > 0

                if self.local_segmentation_file is not None:
                    hf_seg_path = Path(path, self.local_segmentation_file)
                    if self.exists_fn(hf_seg_path):
                        hf_seg = read_cv2(self.open_fn(hf_seg_path), cv2.IMREAD_UNCHANGED)
                        if hf_seg.shape[:2] != instance["local_mask"].shape:
                            hf_seg = cv2.resize(
                                hf_seg,
                                (instance["local_mask"].shape[1], instance["local_mask"].shape[0]),
                                interpolation=cv2.INTER_NEAREST,
                            )
                        instance["local_segmentation"] = hf_seg.astype(np.int32)

        return instance

    def _process_instance(self, instance: dict):
        if instance is None:
            return None

        image, depth, depth_mask, depth_mask_inf, intrinsics = (
            instance["image"],
            instance["depth"],
            instance["depth_mask"],
            instance["depth_mask_inf"],
            instance["intrinsics"],
        )
        segmentation_mask, segmentation_labels = (
            instance.get("segmentation_mask", None),
            instance.get("segmentation_labels", None),
        )
        normal, normal_mask = instance.get("normal", None), instance.get("normal_mask", None)

        raw_height, raw_width = image.shape[:2]
        raw_horizontal, raw_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
        raw_pixel_w, raw_pixel_h = raw_horizontal / raw_width, raw_vertical / raw_height
        tgt_width, tgt_height = instance["width"], instance["height"]
        tgt_aspect = tgt_width / tgt_height

        # set expected target view field
        tgt_horizontal = min(raw_horizontal, raw_vertical * tgt_aspect)
        tgt_vertical = tgt_horizontal / tgt_aspect

        # set target view direction
        cu, cv = 0.5, 0.5
        direction = utils3d.np.unproject_cv(
            np.array([[cu, cv]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=intrinsics
        )[0]
        R = utils3d.np.rotation_matrix_from_vectors(direction, np.array([0, 0, 1], dtype=np.float32))

        # restrict target view field within the raw view
        corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
        corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1) @ (
            np.linalg.inv(intrinsics).T @ R.T
        )  # corners in viewport's camera plane
        corners = corners[:, :2] / corners[:, 2:3]

        warp_horizontal, warp_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
        for i in range(4):
            intersection, _ = utils3d.np.ray_intersection(
                np.array([0.0, 0.0]),
                np.array([[tgt_aspect, 1.0], [tgt_aspect, -1.0]]),
                corners[i - 1],
                corners[i] - corners[i - 1],
            )
            warp_horizontal, warp_vertical = (
                min(warp_horizontal, 2 * np.abs(intersection[:, 0]).min()),
                min(warp_vertical, 2 * np.abs(intersection[:, 1]).min()),
            )
        tgt_horizontal, tgt_vertical = min(tgt_horizontal, warp_horizontal), min(tgt_vertical, warp_vertical)

        # get target view intrinsics
        fx, fy = 1.0 / tgt_horizontal, 1.0 / tgt_vertical
        tgt_intrinsics = utils3d.np.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).astype(np.float32)

        # do homogeneous transformation with the rotation and intrinsics
        # 4.1 The image and depth is resized first to approximately the same pixel size as the target image with PIL's antialiasing resampling
        tgt_pixel_w, tgt_pixel_h = (
            tgt_horizontal / tgt_width,
            tgt_vertical / tgt_height,
        )  # (should be exactly the same for x and y axes)
        rescaled_w, rescaled_h = int(raw_width * raw_pixel_w / tgt_pixel_w), int(raw_height * raw_pixel_h / tgt_pixel_h)
        image = np.array(Image.fromarray(image).resize((rescaled_w, rescaled_h), Image.Resampling.LANCZOS))

        depth, depth_mask = utils3d.np.masked_nearest_resize(depth, mask=depth_mask, size=(rescaled_h, rescaled_w))
        distance = norm3d(utils3d.np.depth_map_to_point_map(depth, intrinsics=intrinsics))
        segmentation_mask = (
            cv2.resize(segmentation_mask, (rescaled_w, rescaled_h), interpolation=cv2.INTER_NEAREST)
            if segmentation_mask is not None
            else None
        )
        if normal is not None:
            # NOTE: `utils3d.np.masked_nearest_resize` takes size as (H, W) -- the
            # opposite of cv2's (W, H) and of `mask_aware_nearest_resize_numpy`.
            normal, normal_mask = utils3d.np.masked_nearest_resize(
                normal, mask=normal_mask, size=(rescaled_h, rescaled_w)
            )

        depth_mask_inf = (
            cv2.resize(depth_mask_inf.astype(np.uint8), (rescaled_w, rescaled_h), interpolation=cv2.INTER_NEAREST) > 0
        )

        # 4.2 calculate homography warping
        transform = intrinsics @ np.linalg.inv(R) @ np.linalg.inv(tgt_intrinsics)
        uv_tgt = utils3d.np.uv_map(tgt_height, tgt_width)
        pts = np.concatenate([uv_tgt, np.ones((tgt_height, tgt_width, 1), dtype=np.float32)], axis=-1) @ transform.T
        uv_remap = pts[:, :, :2] / (pts[:, :, 2:3] + 1e-12)
        pixel_remap = utils3d.np.uv_to_pixel(uv_remap, (rescaled_h, rescaled_w)).astype(np.float32)

        tgt_image = cv2.remap(image, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_LINEAR)
        tgt_distance = cv2.remap(distance, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST)
        tgt_ray_length = utils3d.np.unproject_cv(uv_tgt, np.ones_like(uv_tgt[:, :, 0]), intrinsics=tgt_intrinsics)
        tgt_ray_length = (
            tgt_ray_length[:, :, 0] ** 2 + tgt_ray_length[:, :, 1] ** 2 + tgt_ray_length[:, :, 2] ** 2
        ) ** 0.5
        tgt_depth = tgt_distance / (tgt_ray_length + 1e-12)
        tgt_depth_mask = (
            cv2.remap(depth_mask.astype(np.uint8), pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST) > 0
        )
        tgt_segmentation_mask = (
            cv2.remap(segmentation_mask, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST)
            if segmentation_mask is not None
            else None
        )
        tgt_depth_mask_inf = (
            cv2.remap(depth_mask_inf.astype(np.uint8), pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST)
            > 0
        )
        tgt_normal = (
            cv2.remap(normal, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_LINEAR) @ R.T
            if normal is not None
            else None
        )
        tgt_normal_mask = (
            cv2.remap(normal_mask.astype(np.uint8), pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST) > 0
            if normal_mask is not None
            else None
        )

        # NOTE: cv2.resize / cv2.remap take size as (W, H), unlike the
        # `masked_nearest_resize` call above.
        local_mask = instance.get("local_mask", None)
        if local_mask is not None:
            local_mask = cv2.resize(
                local_mask.astype(np.uint8), (rescaled_w, rescaled_h), interpolation=cv2.INTER_NEAREST
            )
            tgt_local_mask = cv2.remap(local_mask, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST) > 0
        else:
            tgt_local_mask = None

        local_segmentation = instance.get("local_segmentation", None)
        if local_segmentation is not None:
            # int32 round-trips through resize/remap under INTER_NEAREST.
            local_segmentation = cv2.resize(
                local_segmentation, (rescaled_w, rescaled_h), interpolation=cv2.INTER_NEAREST
            )
            tgt_local_segmentation = cv2.remap(
                local_segmentation, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST
            )
        else:
            tgt_local_segmentation = None

        # drop depth greater than drop_max_depth
        max_depth = np.nanquantile(np.where(tgt_depth_mask, tgt_depth, np.nan), 0.01) * self.drop_max_depth
        tgt_depth_mask &= tgt_depth <= max_depth
        tgt_depth = np.nan_to_num(tgt_depth, nan=0.0)

        if self.depth_unit is not None:
            tgt_depth *= self.depth_unit

        if not np.any(tgt_depth_mask):
            # always make sure that mask is not empty, otherwise the loss calculation will crash
            tgt_depth_mask = np.ones_like(tgt_depth_mask)
            tgt_depth = np.ones_like(tgt_depth)
            instance["label_type"] = "invalid"

        tgt_depth_mask_fin = ~tgt_depth_mask_inf if self.treat_nan_as_finite else tgt_depth_mask

        edge_mask = depth_occlusion_edge_numpy(tgt_depth, mask=tgt_depth_mask, thickness=2, tol=0.01)

        tgt_pts = utils3d.np.unproject_cv(uv_tgt, tgt_depth, intrinsics=tgt_intrinsics)

        # Process segmentation labels
        if segmentation_mask is not None:
            for k in ["undefined", "unannotated", "background", "sky"]:
                if k in segmentation_labels:
                    del segmentation_labels[k]
            seg_id2count = dict(zip(*np.unique(tgt_segmentation_mask, return_counts=True)))
            sorted_labels = sorted(
                segmentation_labels.keys(), key=lambda x: seg_id2count.get(segmentation_labels[x], 0), reverse=True
            )
            segmentation_labels = {
                k: segmentation_labels[k]
                for k in sorted_labels[: self.max_segments]
                if seg_id2count.get(segmentation_labels[k], 0) >= self.min_seg_area
            }

        instance.update(
            {
                "image": torch.from_numpy(tgt_image.astype(np.float32) / 255.0).permute(2, 0, 1),
                "depth": torch.from_numpy(tgt_depth).float(),
                "depth_mask": torch.from_numpy(tgt_depth_mask).bool(),
                "depth_mask_fin": torch.from_numpy(tgt_depth_mask_fin).bool(),
                "depth_mask_inf": torch.from_numpy(tgt_depth_mask_inf).bool(),
                "edge_mask": torch.from_numpy(edge_mask).bool(),
                "intrinsics": torch.from_numpy(tgt_intrinsics).float(),
                "points": torch.from_numpy(tgt_pts).float(),
                "normal": torch.from_numpy(tgt_normal).float() if tgt_normal is not None else None,
                "normal_mask": torch.from_numpy(tgt_normal_mask).bool() if tgt_normal_mask is not None else None,
                "segmentation_mask": torch.from_numpy(tgt_segmentation_mask).long()
                if tgt_segmentation_mask is not None
                else None,
                "segmentation_labels": segmentation_labels,
                "local_mask": torch.from_numpy(tgt_local_mask).bool() if tgt_local_mask is not None else None,
                "local_segmentation": torch.from_numpy(tgt_local_segmentation).long()
                if tgt_local_segmentation is not None
                else None,
                "is_metric": self.depth_unit is not None,
                "has_sharp_boundary": self.has_sharp_boundary,
                "has_clean_normal": self.has_clean_normal,
            }
        )

        instance = {k: v for k, v in instance.items() if v is not None}

        return instance

    def _collate_batch(self, instances: list[dict[str, Any]]):
        instances = [instance for instance in instances if instance is not None]
        batch = {
            k: torch.stack([instance[k] for instance in instances], dim=0)
            for k in [
                "image",
                "depth",
                "depth_mask",
                "depth_mask_fin",
                "depth_mask_inf",
                "edge_mask",
                "intrinsics",
                "points",
            ]
        }
        for key in ["normal", "normal_mask", "segmentation_mask"]:
            if key in instances[0]:
                batch[key] = torch.stack([instance[key] for instance in instances], dim=0)
        for key in ["local_mask", "local_segmentation"]:
            values = [instance.get(key) for instance in instances]
            if all(value is not None for value in values):
                batch[key] = torch.stack(values)
            elif any(value is not None for value in values):
                batch[key] = values
        if "segmentation_labels" in instances[0]:
            batch["segmentation_labels"] = [instance["segmentation_labels"] for instance in instances]
        batch = {
            "label_type": [instance.get("label_type") for instance in instances],
            "is_metric": [instance["is_metric"] for instance in instances],
            "has_sharp_boundary": [instance["has_sharp_boundary"] for instance in instances],
            "has_clean_normal": [instance["has_clean_normal"] for instance in instances],
            "info": [{"filename": instance["filename"]} for instance in instances],
            **batch,
        }
        return batch

    def start(self):
        self.pipeline.start()

    def stop(self):
        self.pipeline.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        if hasattr(self, "indexed_tar"):
            self.indexed_tar.close()

    def get(self):
        return self.pipeline.get()
