import itertools
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
import torch.amp
import torch.nn.functional as F
import torch.utils
import torch.utils.checkpoint
import torch.version
import utils3d
from einops import rearrange
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download, load_torch_model
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from specbuild import REGISTRY, build
from torch import nn

from surge.models.modules.encoders.base import BaseEncoder
from surge.models.modules.heads.nad import NAD
from surge.utils.geometry import image_size_from_area
from surge.utils.geometry_torch import normalized_view_plane_uv, recover_focal_shift

logger = logging.getLogger(__name__)


@REGISTRY.register()
class SurGe(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        encoder: dict[str, Any],
        points_head: dict[str, Any] | None = None,
        remap_output: Literal["linear", "exp"] = "exp",
        concat_uv: list[bool] | bool = True,
        trained_output_area_range: tuple[int, int] = (262144, 717312),
        pretrained: str | None = None,
    ):
        super().__init__()

        self.encoder: BaseEncoder = build(encoder)
        if points_head is not None:
            self.points_head: NAD = build(points_head)
        self.remap_output = remap_output
        self.concat_uv = concat_uv
        self._compile_enabled = False
        self.trained_output_area_range = tuple(trained_output_area_range)

        if pretrained:
            self._load_pretrained_weights(pretrained)

    def forward(
        self,
        image: torch.Tensor,
        output_size: tuple[int, int],
        head_autocast_dtype: torch.dtype | None = None,
        return_points_raw: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, _, img_h, img_w = image.shape
        aspect_ratio = img_w / img_h
        height, width = output_size
        if min(height, width) < 16 or height % 16 or width % 16:
            raise ValueError(f"output_size must be positive multiples of 16, got {output_size}")
        base_h, base_w = height // 16, width // 16

        # Backbone
        if self._compile_enabled:
            torch._dynamo.mark_dynamic(image, (2, 3))
        features, _ = self.encoder(image, base_h, base_w, return_class_token=True)
        if not isinstance(features, list):
            features = [features, None, None, None, None]

        # Multi-scale view-plane features follow MoGe-2.
        # https://github.com/microsoft/MoGe/blob/07444410f1e33f402353b99d6ccd26bd31e469e8/moge/model/v2.py#L146-L160
        for level, concat_uv in zip(
            range(len(features)),
            self.concat_uv if isinstance(self.concat_uv, Sequence) else itertools.repeat(self.concat_uv),
        ):
            if not concat_uv:
                continue
            uv = normalized_view_plane_uv(
                width=base_w * 2**level,
                height=base_h * 2**level,
                aspect_ratio=aspect_ratio,
                dtype=image.dtype,
                device=image.device,
            )
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            if features[level] is None:
                features[level] = uv
            else:
                features[level] = torch.concat([features[level], uv], dim=1)

        if self._compile_enabled:
            for feature in features:
                if feature is not None:
                    torch._dynamo.mark_dynamic(feature, (2, 3))

        # Override head autocast, e.g. FP16 head with a BF16 encoder.
        with (
            torch.autocast(image.device.type, dtype=head_autocast_dtype)
            if head_autocast_dtype is not None
            else nullcontext()
        ):
            # Head
            points = self.points_head(features)[-1]

        assert points.dtype == torch.float32
        with torch.autocast(device_type=image.device.type, enabled=False):
            output = {"points": self._remap_points(rearrange(points, "b c h w -> b h w c"))}
            if return_points_raw:
                output["points_raw"] = points
            return output

    # Camera recovery and reprojection are based on MoGe-2.
    # https://github.com/microsoft/MoGe/blob/07444410f1e33f402353b99d6ccd26bd31e469e8/moge/model/v2.py#L255-L276
    @torch.inference_mode()
    def infer(
        self,
        image: torch.Tensor,
        *,
        forward_output_area: int | Literal["min", "max"] = "max",
        resize_output: bool = True,
        force_projection: bool = True,
        fov_x: float | torch.Tensor | None = None,
        return_native_points: bool = False,
        head_autocast_dtype: torch.dtype | None = None,
        _model: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        User-friendly inference function

        ### Parameters
        - `image`: input image tensor of shape (B, 3, H, W)
        - `forward_output_area`: approximate forward-pass area in pixels. Use `"min"` or `"max"` for the
          smallest or largest area in the checkpoint's training range. Defaults to `"max"`.
        - `resize_output`: if True, bilinearly resize decoder logits to the input image size after fitting the camera at native resolution. Default: True
        - `force_projection`: if True, the output point map will be computed using the actual depth map. Default: True
        - `fov_x`: the horizontal camera FoV in degrees. If None, it will be inferred from the predicted point map. Default: None

        ### Returns

        A dictionary containing the following keys:
        - `points`: output tensor of shape (B, H, W, 3).
        - `depth`: tensor of shape (B, H, W) containing the depth map.
        - `intrinsics`: tensor of shape (B, 3, 3) containing the camera intrinsics.
        """
        device = next(self.parameters()).device

        image = image.to(device)
        H, W = image.shape[-2:]
        aspect_ratio = W / H

        if forward_output_area == "min":
            forward_output_area = self.trained_output_area_range[0]
        elif forward_output_area == "max":
            forward_output_area = self.trained_output_area_range[-1]
        output_size = image_size_from_area(forward_output_area, aspect_ratio, 16)
        resize = resize_output and output_size != (H, W)
        model = self if _model is None else _model
        output = model(
            image,
            output_size=output_size,
            head_autocast_dtype=head_autocast_dtype,
            return_points_raw=resize,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            points = output["points"]
            diagonal = (1 + aspect_ratio**2) ** 0.5
            focal = None
            if fov_x is not None:
                # Focal length is relative to half the image diagonal.
                half_fov = torch.as_tensor(fov_x, dtype=points.dtype, device=device) / 2
                focal = aspect_ratio / diagonal / half_fov.deg2rad().tan()
                focal = focal.expand(points.shape[0])
            focal, shift = recover_focal_shift(points, focal=focal, aspect_ratio=aspect_ratio)
            fy = focal / 2 * diagonal
            intrinsics = utils3d.pt.intrinsics_from_focal_center(fy / aspect_ratio, fy, 0.5, 0.5)

            if resize:
                logits = F.interpolate(output["points_raw"], (H, W), mode="bilinear", align_corners=False)
                points = self._remap_points(logits.movedim(1, -1))
            depth = points[..., 2] + shift[:, None, None]

            if force_projection:
                uv = normalized_view_plane_uv(
                    width=depth.shape[-1],
                    height=depth.shape[-2],
                    aspect_ratio=aspect_ratio,
                    dtype=depth.dtype,
                    device=device,
                )
                xy = (uv / focal[:, None, None, None]) * depth[..., None]
            else:
                xy = points[..., :2]
            points = torch.cat((xy, depth[..., None]), dim=-1)

        result = {"points": points, "depth": depth, "intrinsics": intrinsics}
        if return_native_points:
            result["native_points"] = output["points"]
        return result

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.remap_output == "linear":
            pass
        elif self.remap_output == "exp":
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            points = torch.cat([xy * z, z], dim=-1)
        else:
            raise ValueError(f"Invalid remap output type: {self.remap_output}")
        return points

    def enable_gradient_checkpointing(self):
        self.encoder.enable_gradient_checkpointing()
        self.points_head.enable_gradient_checkpointing()

    def enable_compile(self):
        self.points_head.compile()
        self._compile_enabled = True

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        strict: bool = True,
        map_location: str | torch.device = "cpu",
        **kwargs,
    ):
        """Restore a Hub model, Hugging Face directory, or trainloop .pt file in eval mode."""
        checkpoint = Path(pretrained_model_name_or_path)
        if checkpoint.suffix != ".pt":
            return super().from_pretrained(
                pretrained_model_name_or_path,
                strict=strict,
                map_location=map_location,
                **kwargs,
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        spec = torch.load(checkpoint.with_name("config.pt"), map_location="cpu", weights_only=True)["model"]
        spec.pop("pretrained", None)
        model = build(spec, recursive=False)
        _load_weights(model, checkpoint, strict=strict, map_location=map_location)
        return model.eval()

    @classmethod
    def _from_pretrained(cls, *, model_id, config=None, **kwargs):
        if config and "num_tokens_range" in config:
            kwargs.setdefault(
                "trained_output_area_range",
                tuple(n * 16**2 for n in config["num_tokens_range"]),
            )
        kwargs.pop("pretrained", None)
        return super()._from_pretrained(model_id=model_id, **kwargs)

    def _load_pretrained_weights(self, source):
        logger.info("Loading pretrained weights from %s", source)
        path = Path(source)
        if path.suffix not in (".pt", ".safetensors") and not path.exists():
            path = Path(hf_hub_download(source, SAFETENSORS_SINGLE_FILE))
        missing, unexpected = _load_weights(self, path, strict=False)
        if missing:
            logger.warning("Missing keys in pretrained weights: %s", ", ".join(sorted(missing)))
        if unexpected:
            logger.warning(
                "Unexpected keys in pretrained weights: %s",
                ", ".join(sorted(unexpected)),
            )


def _load_weights(model, path, *, strict, map_location="cpu"):
    if path.suffix != ".pt":
        return load_torch_model(model, path, strict=strict, map_location=map_location)

    state_dict = torch.load(path, map_location=map_location, weights_only=True)
    if "n_averaged" in state_dict:
        del state_dict["n_averaged"]
        nn.modules.utils.consume_prefix_in_state_dict_if_present(state_dict, "module.")
    return model.load_state_dict(state_dict, strict=strict)
