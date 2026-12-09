# Based on MoGe's training pipeline for sampling datasets and warping images and depth.
# SurGe samples input and supervision resolutions separately.
# https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/train/dataloader.py#L34-L411

import math
import os
import random
from pathlib import Path
from typing import Any

import itar
import numpy as np
import pipeline
import torch
import utils3d

from surge.utils.geometry import image_size_from_area
from surge.utils.geometry_numpy import depth_occlusion_edge_numpy
from surge.utils.io import read_depth, read_image, read_index, read_meta

from .augmentation import image_color_augmentation, sample_perspective, warp_perspective

_NO_BUCKET = object()


class TrainDataLoaderPipeline:
    def __init__(self, config: dict, batch_size: int, buffer_size: int = 8, seed: int | None = None):
        self.config = config
        self._rng = random.Random(random.getrandbits(128) if seed is None else seed)

        num_load_workers = int(os.environ.get("SURGE_NUM_LOAD_WORKERS", "4"))
        num_process_workers = int(os.environ.get("SURGE_NUM_PROCESS_WORKERS", "8"))

        self.batch_size = batch_size
        self.input_area_range = config["input_area_range"]
        self.input_area_distribution = config.get("input_area_distribution", {"type": "uniform"})
        self.max_input_output_area_ratio = config.get("max_input_output_area_ratio")
        self.output_area_range = config["output_area_range"]
        self.output_area_distribution = config.get("output_area_distribution", {"type": "uniform"})
        self.output_area_max_probability = config.get("output_area_max_probability", 0.0)
        self.output_size_multiple = config.get("output_size_multiple", 16)
        self.aspect_ratio_range = config["aspect_ratio_range"]
        if not 0 <= self.output_area_max_probability <= 1:
            raise ValueError("output_area_max_probability must be between 0 and 1")
        if self.max_input_output_area_ratio is not None and self.max_input_output_area_ratio <= 0:
            raise ValueError("max_input_output_area_ratio must be positive")
        if self.output_size_multiple < 1:
            raise ValueError("output_size_multiple must be positive")
        self.clamp_max_depth = config.get("clamp_max_depth", 1000.0)
        self.fov_range_absolute = config.get("fov_range_absolute", (1, 179))
        self.fov_range_relative = config.get("fov_range_relative", (0.01, 1.0))
        self.resolution_aware_fov = config.get("resolution_aware_fov", False)
        self.center_augmentation = config.get("center_augmentation", 0.5)
        self.image_augmentation = config.get("image_augmentation", [])
        # Reject-and-resample: if the warped finite-depth ratio (probed at low
        # resolution) falls below ``min_valid_after_warp``, we resample the
        # perspective up to ``resample_max_retries`` extra times and keep the
        # best attempt. Per-dataset overrides are honored via the dataset cfg.
        self.min_valid_after_warp = config.get("min_valid_after_warp", 0.01)
        self.resample_max_retries = config.get("resample_max_retries", 8)

        # Load datasets
        self.datasets = {}
        for name, dataset in config["datasets"].items():
            index = dataset.get("index", ".index.txt")
            self.datasets[name] = {
                **dataset,
                "path": dataset["path"],
                "filenames": index if isinstance(index, list) else read_index(Path(dataset["path"], index)),
            }

            if (indexed_tar_path := Path(dataset["path"], "data.itar")).exists():
                indexed_tar = itar.open(indexed_tar_path)
                self.datasets[name]["indexed_tar"] = indexed_tar
                self.datasets[name]["open"] = lambda path, _indexed_tar=indexed_tar, _dir=indexed_tar_path.parent: (
                    _indexed_tar.file(  # early-bind trick
                        str(path.relative_to(_dir))
                    )
                )
            else:
                self.datasets[name]["open"] = lambda path: path
        self.dataset_names = list(config["datasets"])
        self.dataset_weights = [dataset["weight"] for dataset in config["datasets"].values()]

        # Build pipeline
        # Regroup by source batch so that ``Filter`` dropping invalid
        # instances does not lead to mixed-size batches.
        self._batch_grouper = _SourceBatchGroup(self.batch_size)
        self.pipeline = pipeline.Sequential(
            [
                self._sample_batch,
                pipeline.Unbatch(),
                pipeline.Parallel([self._load_instance] * num_load_workers),
                pipeline.Parallel([self._process_instance] * num_process_workers),
                pipeline.Filter(lambda instance: instance["label_type"] != "invalid"),
                self._batch_grouper,
                self._collate_batch,
                pipeline.Buffer(buffer_size),
            ]
        )

    def _sample_batch(self):
        rng = self._rng
        batch_id = 0
        while True:
            # Depending on the sample strategy, choose a dataset and a filename
            batch_id += 1
            batch = []

            # Sample instances
            for _ in range(self.batch_size):
                dataset_name = rng.choices(self.dataset_names, weights=self.dataset_weights)[0]
                filename = rng.choice(self.datasets[dataset_name]["filenames"])

                path = Path(self.datasets[dataset_name]["path"], filename)

                instance = {
                    "batch_id": batch_id,
                    "seed": rng.randint(0, 2**32 - 1),
                    "dataset": dataset_name,
                    "filename": filename,
                    "path": path,
                    "label_type": self.datasets[dataset_name]["label_type"],
                }
                batch.append(instance)

            # Input and output areas are independent properties: the former
            # describes the supplied image raster, while the latter controls
            # model compute and the native supervision raster.
            input_area = self._sample_area(rng, self.input_area_range, self.input_area_distribution)
            if (
                self.output_area_range[0] == self.output_area_range[1]
                or rng.random() < self.output_area_max_probability
            ):
                output_area = self.output_area_range[1]
            else:
                output_area = self._sample_area(rng, self.output_area_range, self.output_area_distribution)
            if self.max_input_output_area_ratio is not None:
                input_area = min(input_area, self.max_input_output_area_ratio * output_area)

            aspect_ratio_ranges = [
                self.datasets[instance["dataset"]].get("aspect_ratio_range", self.aspect_ratio_range)
                for instance in batch
            ]
            aspect_ratio_range = (min(r[0] for r in aspect_ratio_ranges), max(r[1] for r in aspect_ratio_ranges))
            sampled_aspect_ratio = rng.uniform(*aspect_ratio_range)

            input_height, input_width = image_size_from_area(input_area, sampled_aspect_ratio)
            # The input raster defines the exact square-pixel view aspect. Its
            # integer rounding is therefore reflected in all view geometry.
            aspect_ratio = input_width / input_height
            output_height, output_width = image_size_from_area(
                output_area,
                aspect_ratio,
                self.output_size_multiple,
            )
            for instance in batch:
                instance.update(
                    {
                        "input_width": input_width,
                        "input_height": input_height,
                        "output_width": output_width,
                        "output_height": output_height,
                        "aspect_ratio": aspect_ratio,
                    }
                )

            yield batch

    @staticmethod
    def _sample_area(rng: random.Random, area_range: list[int], distribution: dict[str, Any]) -> float:
        area_min, area_max = area_range
        if not 0 < area_min <= area_max:
            raise ValueError(f"Invalid area range: {area_range}")
        if area_min == area_max:
            return float(area_min)

        match distribution["type"]:
            case "uniform":
                return rng.uniform(area_min, area_max)
            case "log_uniform":
                t = rng.random()
            case "log_beta":
                t = rng.betavariate(distribution["alpha"], distribution["beta"])
            case distribution_type:
                raise ValueError(f"Unknown area distribution: {distribution_type}")
        return math.exp(math.log(area_min) + t * (math.log(area_max) - math.log(area_min)))

    def _load_instance(self, instance: dict):
        try:
            open_fn = self.datasets[instance["dataset"]]["open"]

            image = read_image(
                open_fn(Path(instance["path"], self.datasets[instance["dataset"]].get("image", "image.jpg")))
            )
            depth = read_depth(
                open_fn(Path(instance["path"], self.datasets[instance["dataset"]].get("depth", "depth.png")))
            )
            meta = read_meta(open_fn(Path(instance["path"], "meta.json")))
            intrinsics = np.array(meta["intrinsics"], dtype=np.float32)
            depth *= meta.get("metric_scale", meta.get("depth_scale", 1.0))
            instance.update(image=image, depth=depth, intrinsics=intrinsics)
        except Exception as e:  # noqa: BLE001 - skip unreadable training samples
            print(f"Failed to load instance {instance['dataset']}/{instance['filename']} because of exception:", e)
            instance["label_type"] = "invalid"
        return instance

    def _process_instance(self, instance: dict[str, np.ndarray | str | float | bool]):
        if instance["label_type"] == "invalid":
            return instance

        raw_image, raw_depth, raw_intrinsics = instance["image"], instance["depth"], instance["intrinsics"]
        raw_finite_mask = np.isfinite(raw_depth)
        depth_unit = self.datasets[instance["dataset"]].get("depth_unit", None)

        input_width, input_height = instance["input_width"], instance["input_height"]
        tgt_width, tgt_height = instance["output_width"], instance["output_height"]
        aspect_ratio = instance["aspect_ratio"]
        raster_aspect_ratio = tgt_width / tgt_height

        rng = np.random.default_rng(instance["seed"])

        # Sample perspective transformation with reject-and-resample on the
        # coarse warped finite-depth ratio. This avoids spending the
        # expensive full-res warp budget on viewpoints that land entirely
        # in NaN regions (sky / empty background).
        dataset = self.datasets[instance["dataset"]]
        resolution_aware_fov = dataset.get("resolution_aware_fov", self.resolution_aware_fov)
        min_valid_after_warp = dataset.get("min_valid_after_warp", self.min_valid_after_warp)
        resample_max_retries = dataset.get("resample_max_retries", self.resample_max_retries)
        probe_height = 64
        probe_width = max(1, round(probe_height * raster_aspect_ratio))
        probe_mask = raw_finite_mask.astype(np.uint8)
        best_ratio = -1.0
        for _ in range(resample_max_retries + 1):
            sampled_intrinsics, sampled_rotation = sample_perspective(
                raw_intrinsics,
                tgt_aspect=aspect_ratio,
                center_augmentation=dataset.get("center_augmentation", self.center_augmentation),
                fov_range_absolute=dataset.get("fov_range_absolute", self.fov_range_absolute),
                fov_range_relative=dataset.get("fov_range_relative", self.fov_range_relative),
                rng=rng,
                # Use the supervision raster's support.
                src_size=raw_depth.shape[:2] if resolution_aware_fov else None,
                tgt_size=(tgt_height, tgt_width) if resolution_aware_fov else None,
            )
            sampled_transform = sampled_intrinsics @ sampled_rotation @ np.linalg.inv(raw_intrinsics)
            valid_ratio = warp_perspective(
                probe_mask,
                sampled_transform,
                (probe_height, probe_width),
                interpolation="nearest",
            ).mean()
            if valid_ratio > best_ratio:
                best_ratio = valid_ratio
                tgt_intrinsics, transform = sampled_intrinsics, sampled_transform
            if valid_ratio >= min_valid_after_warp:
                break
        del probe_mask

        # Warp
        # - Warp image
        tgt_image = warp_perspective(
            raw_image,
            transform,
            tgt_size=(input_height, input_width),
            interpolation="lanczos",
        )
        # - Warp depth
        occlusion_edge_mask = depth_occlusion_edge_numpy(raw_depth, mask=raw_finite_mask, thickness=2, tol=0.01)
        tgt_edge_mask = warp_perspective(
            occlusion_edge_mask.astype(np.uint8), transform, (tgt_height, tgt_width), interpolation="nearest"
        ).astype(bool)
        depth_bilinear_mask = raw_finite_mask & ~occlusion_edge_mask
        warped_depth_bilinear_mask = warp_perspective(
            depth_bilinear_mask.astype(np.float32), transform, (tgt_height, tgt_width), interpolation="bilinear"
        )
        warped_depth_nearest = warp_perspective(
            raw_depth, transform, (tgt_height, tgt_width), interpolation="nearest", sparse_mask=~np.isnan(raw_depth)
        )
        # Bilinear interpolation in disparity space maintains planar surfaces.
        warped_disparity_bilinear = warp_perspective(
            1 / raw_depth, transform, (tgt_height, tgt_width), interpolation="bilinear"
        )
        with np.errstate(divide="ignore"):
            warped_depth_bilinear = 1 / warped_disparity_bilinear
        warped_depth = np.where(warped_depth_bilinear_mask == 1.0, warped_depth_bilinear, warped_depth_nearest)
        warped_depth = np.where(warped_depth > 0, warped_depth, np.nan)
        tgt_uvhomo = np.concatenate(
            [utils3d.np.uv_map((tgt_height, tgt_width)), np.ones((tgt_height, tgt_width, 1), dtype=np.float32)], axis=-1
        )
        tgt_depth = warped_depth / np.dot(tgt_uvhomo, np.linalg.inv(transform)[2, :])
        # Losses require at least one finite GT point per image. Reject views
        # with insufficient finite depth; the pipeline filters invalid instances.
        if np.isfinite(tgt_depth).sum() / tgt_depth.size < 0.001:
            tgt_depth = np.ones_like(tgt_depth)
            instance["label_type"] = "invalid"

        image_augmentation = self.datasets[instance["dataset"]].get("image_augmentation", self.image_augmentation)

        # Flip augmentation
        if "flipping" in image_augmentation and rng.choice([True, False]):
            tgt_image = np.flip(tgt_image, axis=1).copy()
            tgt_depth = np.flip(tgt_depth, axis=1).copy()
            tgt_edge_mask = np.flip(tgt_edge_mask, axis=1).copy()
            assert (
                tgt_intrinsics[0, 2] == 0.5 and tgt_intrinsics[1, 2] == 0.5
            )  # not implemented. if cx != 0.5, flip intrinsics accordingly.

        tgt_image = image_color_augmentation(
            tgt_image,
            augmentations=image_augmentation,
            rng=rng,
            depth=tgt_depth,
        )

        if depth_unit is not None:
            tgt_depth *= depth_unit
        # Clip maximum depth
        max_depth = np.nanquantile(np.where(np.isfinite(tgt_depth), tgt_depth, np.nan), 0.01) * self.clamp_max_depth
        tgt_depth = np.where(np.isfinite(tgt_depth), np.clip(tgt_depth, 0, max_depth), tgt_depth)

        tgt_depth_mask = np.isfinite(tgt_depth)
        instance.update(
            {
                "image": torch.from_numpy(tgt_image.astype(np.float32) / 255.0).permute(2, 0, 1),
                "depth": torch.from_numpy(tgt_depth).float(),
                "depth_mask": torch.from_numpy(tgt_depth_mask).bool(),
                "edge_mask": torch.from_numpy(tgt_edge_mask).bool(),
                "intrinsics": torch.from_numpy(tgt_intrinsics).float(),
            }
        )
        return instance

    def _collate_batch(self, instances: list[dict[str, Any]]):
        tensor_keys = ["image", "depth", "depth_mask", "edge_mask", "intrinsics"]
        batch = {k: torch.stack([instance[k] for instance in instances], dim=0) for k in tensor_keys}
        batch = {
            "aspect_ratio": instances[0]["aspect_ratio"],
            "output_size": (instances[0]["output_height"], instances[0]["output_width"]),
            "label_type": [instance["label_type"] for instance in instances],
            "info": [{"dataset": instance["dataset"], "filename": instance["filename"]} for instance in instances],
            **batch,
        }
        return batch

    def get(self, timeout: float | None = None) -> dict[str, torch.Tensor | str]:
        return self.pipeline.get(timeout=timeout)

    def profile(self) -> str:
        text = self.pipeline.profile()
        grouper = getattr(self, "_batch_grouper", None)
        if grouper is not None and grouper.num_incomplete_batches > 0:
            text += (
                f"\nDropped {grouper.num_incomplete_batches} incomplete batches "
                f"({grouper.num_dropped_instances} instances) whose siblings were invalid"
            )
        return text

    def start(self):
        self.pipeline.start()

    def stop(self):
        self.pipeline.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        for dataset in self.datasets.values():
            if "indexed_tar" in dataset:
                dataset["indexed_tar"].close()
        return False


class _SourceBatchGroup(pipeline.Batch):
    """Emit complete source batches after invalid instances have been filtered out."""

    def __init__(self, batch_size: int, name: str | None = None):
        super().__init__(batch_size=batch_size, patience=None, name=name)
        self.num_incomplete_batches = 0
        self.num_dropped_instances = 0

    def _discard_incomplete(self, bucket: list):
        if bucket:
            self.num_incomplete_batches += 1
            self.num_dropped_instances += len(bucket)

    def loop(self):
        from pipeline.components import EndOfInput, ExceptionInNode
        from pipeline.queue import ShutDown

        bucket: list = []
        bucket_id = _NO_BUCKET
        try:
            while True:
                item = self.input.get()
                if isinstance(item, (EndOfInput, ExceptionInNode)):
                    # A full bucket is emitted as soon as it fills, so anything
                    # still open here is necessarily incomplete.
                    self._discard_incomplete(bucket)
                    bucket, bucket_id = [], _NO_BUCKET
                    self.output.put(item)
                    continue
                item_id = item.get("batch_id", _NO_BUCKET)
                if item_id != bucket_id:
                    self._discard_incomplete(bucket)
                    bucket, bucket_id = [], item_id
                bucket.append(item)
                if len(bucket) >= self.batch_size:
                    self.output.put(bucket)
                    bucket, bucket_id = [], _NO_BUCKET
        except ShutDown:
            return

    def _default_name(self):
        return f"SourceBatchGroup(size={self.batch_size})"
