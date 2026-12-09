import json

import pytest
import torch
import torch.nn.functional as F
import utils3d

from surge import SurGe


@pytest.mark.parametrize("remap", ["exp", "linear"])
@pytest.mark.parametrize("fov_x", [None, torch.tensor([55.0, 70.0])])
def test_infer_resizes_logits_after_camera_fit(remap, fov_x):
    model = SurGe(
        encoder={"type": "torch.nn.Linear", "in_features": 1, "out_features": 1},
        remap_output=remap,
        trained_output_area_range=(16**2, 32 * 48),
    )
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 48), indexing="ij")
    logits = torch.stack((x, y, 0.5 + x.square() + y.square()))
    logits = torch.stack((logits, logits * 0.8))

    def forward(image, *, output_size, head_autocast_dtype, return_points_raw):
        assert output_size == (32, 48)
        output = {"points": model._remap_points(logits.movedim(1, -1))}
        if return_points_raw:
            output["points_raw"] = logits
        return output

    image = torch.zeros(2, 3, 43, 67)
    kwargs = {"_model": forward, "fov_x": fov_x}
    native = model.infer(image, forward_output_area=32 * 48, resize_output=False, return_native_points=True, **kwargs)
    shift = (native["depth"] - native["native_points"][..., 2])[:, :1, :1]
    resized = model._remap_points(F.interpolate(logits, (43, 67), mode="bilinear", align_corners=False).movedim(1, -1))
    expected_depth = resized[..., 2] + shift
    for project in (False, True):
        out = model.infer(image, force_projection=project, **kwargs)
        torch.testing.assert_close(out["intrinsics"], native["intrinsics"], rtol=0, atol=0)
        torch.testing.assert_close(out["depth"], expected_depth)
        if project:
            expected_points = utils3d.pt.depth_map_to_point_map(expected_depth, intrinsics=native["intrinsics"])
        else:
            expected_points = torch.cat((resized[..., :2], expected_depth[..., None]), dim=-1)
        torch.testing.assert_close(out["points"], expected_points)


@pytest.mark.parametrize("model_name", ["karimknaebel/surge-large"])
def test_pretrained(model_name: str):
    assert not SurGe.from_pretrained(model_name).training


def test_legacy_token_range(tmp_path):
    SurGe(encoder={"type": "torch.nn.Linear", "in_features": 1, "out_features": 1}).save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    del config["trained_output_area_range"]
    config["num_tokens_range"] = [16, 48]
    config_path.write_text(json.dumps(config))

    assert SurGe.from_pretrained(tmp_path).trained_output_area_range == (4096, 12288)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
        ),
    ],
)
def test_infer(device: str):
    model = SurGe.from_pretrained("karimknaebel/surge-large").to(device)
    y, x = torch.meshgrid(torch.arange(512), torch.arange(512), indexing="ij")
    image = torch.stack((x / 511, y / 511, ((x // 64 + y // 64) % 2).float()))[None]

    out = model.infer(image, forward_output_area="min")
    assert out["points"].shape == (1, 512, 512, 3)
    assert torch.isfinite(out["points"]).all()
    indices = torch.linspace(0, 511, 8, device=device).round().long()

    # Torch 2.11 / NATTEN reference, sampled on an RTX 3090.
    # fmt: off
    torch.testing.assert_close(
        out["points"][0, indices[:, None], indices],
        torch.tensor([
            [[-0.370848, -0.370848, 0.694630], [-0.265305, -0.371426, 0.695713], [-0.159044, -0.371102, 0.695106], [-0.053013, -0.371094, 0.695090], [0.053017, -0.371116, 0.695131], [0.159204, -0.371477, 0.695808], [0.265295, -0.371412, 0.695687], [0.371378, -0.371378, 0.695622]],
            [[-0.371182, -0.265130, 0.695256], [-0.265442, -0.265442, 0.696073], [-0.159209, -0.265349, 0.695828], [-0.053073, -0.265365, 0.695872], [0.053097, -0.265486, 0.696190], [0.159480, -0.265801, 0.697014], [0.265889, -0.265889, 0.697246], [0.372301, -0.265929, 0.697351]],
            [[-0.372017, -0.159436, 0.696820], [-0.265846, -0.159507, 0.697132], [-0.159480, -0.159480, 0.697012], [-0.053175, -0.159526, 0.697213], [0.053228, -0.159684, 0.697902], [0.159765, -0.159765, 0.698257], [0.266495, -0.159897, 0.698835], [0.373270, -0.159973, 0.699167]],
            [[-0.372880, -0.053269, 0.698436], [-0.266562, -0.053312, 0.699012], [-0.159934, -0.053311, 0.698997], [-0.053330, -0.053330, 0.699240], [0.053357, -0.053357, 0.699590], [0.160178, -0.053393, 0.700064], [0.267146, -0.053429, 0.700543], [0.374267, -0.053467, 0.701033]],
            [[-0.373890, 0.053413, 0.700328], [-0.267167, 0.053433, 0.700598], [-0.160344, 0.053448, 0.700786], [-0.053444, 0.053444, 0.700737], [0.053454, 0.053454, 0.700862], [0.160468, 0.053489, 0.701329], [0.267553, 0.053511, 0.701609], [0.374782, 0.053540, 0.701999]],
            [[-0.374009, 0.160289, 0.700549], [-0.267487, 0.160492, 0.701435], [-0.160563, 0.160563, 0.701746], [-0.053495, 0.160486, 0.701409], [0.053504, 0.160511, 0.701520], [0.160635, 0.160635, 0.702058], [0.267932, 0.160759, 0.702604], [0.375593, 0.160968, 0.703517]],
            [[-0.373384, 0.266703, 0.699380], [-0.267246, 0.267246, 0.700805], [-0.160537, 0.267561, 0.701630], [-0.053488, 0.267438, 0.701308], [0.053493, 0.267465, 0.701378], [0.160645, 0.267742, 0.702106], [0.268097, 0.268097, 0.703036], [0.375483, 0.268202, 0.703312]],
            [[-0.372103, 0.372103, 0.696980], [-0.266436, 0.373011, 0.698681], [-0.160289, 0.374007, 0.700547], [-0.053385, 0.373698, 0.699967], [0.053441, 0.374088, 0.700698], [0.160426, 0.374327, 0.701145], [0.267689, 0.374765, 0.701967], [0.374636, 0.374636, 0.701725]],
        ], device=device),
        rtol=1e-3,
        atol=1e-5,
    )
    # fmt: on
