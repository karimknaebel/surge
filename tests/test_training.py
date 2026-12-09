import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

cfgx = pytest.importorskip("cfgx")
pytest.importorskip("trainloop")

from surge import SurGe
from surge.evaluation.cli import evaluate
from surge.evaluation.dataloader import EvalDataLoaderPipeline
from surge.evaluation.metrics import compute_metrics
from surge.training.trainer import NonFiniteGradNormHook, Trainer
from surge.utils.io import read_depth, write_depth

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "surge-large"


def test_consecutive_non_finite_grad_norms():
    hook = NonFiniteGradNormHook(2)
    trainer = SimpleNamespace(step=0, step_info={})
    for norm in [torch.nan, torch.inf, 1.0, torch.inf, torch.nan]:
        trainer.step += 1
        trainer.step_info["grad_norm"] = torch.tensor(norm)
        hook.on_after_step(trainer)
    trainer.step += 1
    trainer.step_info["grad_norm"] = torch.tensor(torch.inf)
    with pytest.raises(RuntimeError, match="3 consecutive steps at step 6"):
        hook.on_after_step(trainer)


@pytest.mark.parametrize("height", [16, 257])
def test_depth_png_decoding(tmp_path, height):
    codes = np.arange(height * 256, dtype=np.uint16).reshape(height, 256)
    codes[0, :2] = [0, 65_535]
    info = PngInfo()
    for key, value in {"near": "0.1", "far": "100", "unit": "0.001"}.items():
        info.add_text(key, value)
    path = tmp_path / "depth.png"
    Image.fromarray(codes).save(path, pnginfo=info)
    expected = 0.0001 * 1000 ** ((codes.astype(np.float64) - 1) / 65533)
    expected[codes == 0] = np.nan
    expected[codes == 65535] = np.inf
    np.testing.assert_allclose(read_depth(path), expected, rtol=1e-6)


def test_write_depth_without_finite_pixels(tmp_path):
    depth = np.array([[np.nan, np.inf]], dtype=np.float32)
    path = tmp_path / "depth.png"
    with np.errstate(all="raise"):
        write_depth(path, depth)
    np.testing.assert_array_equal(read_depth(path), depth)


def test_release_stages_share_one_lr_schedule():
    base, hires, final = (cfgx.load(path) for path in sorted(CONFIGS.glob("stage*.py")))
    assert base["lr_schedule"] == hires["lr_schedule"] == final["lr_schedule"]
    assert base["max_steps"] < hires["max_steps"] < final["max_steps"] == final["lr_schedule"]["total_steps"]


def test_gradient_accumulation_uses_process_group(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    cfg = cfgx.load(CONFIGS / "stage1_base_resolution.py", overrides=["micro_batch_size=2"])
    assert Trainer(cfg, tmp_path, "cpu").gradient_accumulation_steps == 16
    with pytest.raises(ValueError, match="must be divisible"):
        Trainer(cfg | {"global_batch_size": 12}, tmp_path, "cpu")


def write_scene(sample):
    sample.mkdir()
    y, x = np.mgrid[:64, :96].astype(np.float32)
    Image.fromarray(np.stack([x, y, x + y], axis=-1).astype(np.uint8)).save(sample / "image.jpg")
    write_depth(sample / "depth.png", 1 + x / 96 + y / 64)
    (sample / "meta.json").write_text(json.dumps({"intrinsics": [[0.9, 0, 0.5], [0, 1.35, 0.5], [0, 0, 1]]}))


@pytest.mark.parametrize(("offset", "expected_f1"), [(0, 1.0), (100, 0.0)])
def test_boundary_f1_on_predicted_depth(offset, expected_f1):
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    depth = 1.0 + (x >= 32)
    points = torch.stack((x, y, depth), dim=-1)
    gt = {
        "depth": depth,
        "points": points,
        "depth_mask": (x - 32).abs().lt(4) & (y - 32).abs().lt(4),
        "intrinsics": torch.eye(3),
        "has_clean_normal": False,
        "has_sharp_boundary": True,
    }
    pred = {
        "depth_scale_invariant": 2 * depth + offset,
        "points_scale_invariant": points,
        "intrinsics": gt["intrinsics"],
    }
    metrics = compute_metrics(pred, gt)["depth"]
    assert metrics["affine_invariant"]["rel"] == pytest.approx(0, abs=1e-5)
    assert metrics["boundary_f1"] == expected_f1


def test_eval_batches_cover_each_shard_once(tmp_path):
    names = [f"scene-{i}" for i in range(5)]
    for name in names:
        write_scene(tmp_path / name)
    Image.fromarray(np.full((64, 96), 255, dtype=np.uint8)).save(tmp_path / names[0] / "mask.png")
    config = {
        "path": str(tmp_path),
        "width": 96,
        "height": 64,
        "batch_size": 2,
        "world_size": 2,
        "local_mask": "mask.png",
    }
    for rank, expected_sizes in enumerate(([2, 1], [2])):
        with EvalDataLoaderPipeline(**config, index=names, rank=rank) as pipeline:
            batches = [pipeline.get() for _ in range(len(pipeline))]
        assert [len(batch["image"]) for batch in batches] == expected_sizes
        if rank == 0:
            mask, missing = batches[0]["local_mask"]
            assert mask.any() and missing is None
        assert [item["filename"] for batch in batches for item in batch["info"]] == (
            names[:3] if rank == 0 else names[3:]
        )
    with EvalDataLoaderPipeline(**config, index=names[:1], rank=1) as pipeline:
        assert len(pipeline) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NAD training requires CUDA")
def test_train_resume_validate_and_evaluate(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    write_scene(tmp_path / "scene")
    (tmp_path / ".index.txt").write_text("scene\n")

    benchmark = {"path": str(tmp_path), "width": 96, "height": 64}
    cfg = cfgx.load(
        CONFIGS / "stage1_base_resolution.py",
        {
            "model": {
                "encoder": cfgx.replace(
                    {
                        "type": "TimmEncoder",
                        "backbone": "vit_tiny_patch16_224",
                        "pretrained": False,
                        "dim_out": 16,
                        "intermediate_layers": [11],
                    }
                ),
                "points_head": {
                    "dim_in": [18, 2, 2, 2, 2],
                    "embed_dim": [16] * 5,
                    "depth": [1] * 5,
                    "head_dim": 16,
                    "kernel_size": 3,
                },
            },
            "validation": cfgx.replace(
                {
                    "extra_steps": [0, 1, 2],
                    "interval": 2,
                    "fp16": True,
                    "datasets": {"scene": benchmark | {"label_type": "synthetic"}},
                }
            ),
            "data": {
                "datasets": cfgx.replace(
                    {
                        "scene": {
                            "path": str(tmp_path),
                            "label_type": "synthetic",
                            "weight": 1,
                        }
                    }
                ),
                "input_area_range": (64 * 96,) * 2,
                "output_area_range": (48 * 80,) * 2,
                "aspect_ratio_range": (1.5, 1.5),
            },
            "compile": False,
            "ema": {},
            "micro_batch_size": 2,
            "global_batch_size": 2,
            "max_steps": 2,
            "logging": {"interval": 1},
        },
    )
    device = torch.device("cuda", 0)
    Trainer(cfg, tmp_path, device).train()
    Trainer(cfg | {"max_steps": 4}, tmp_path, device).train()

    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if "train" in r["data"]["loss"]] == [1, 2, 3, 4]
    assert [r["step"] for r in records if "val.scene" in r["data"]["loss"]] == [0, 1, 2, 4]
    evaluations = tmp_path / "evaluations"
    assert {p.name for p in evaluations.iterdir()} == {f"{step}.eval.json" for step in (0, 1, 2, 4)}
    assert np.isfinite(records[-1]["data"]["loss"]["val.scene"])

    ema_model = SurGe.from_pretrained(tmp_path / "checkpoints/latest/ema.pt").to(device)
    metrics = evaluate(
        ema_model,
        cfg["validation"]["datasets"],
        tmp_path / "eval.json",
        fp16=True,
    )["scene"]
    metrics.pop("runtime")
    saved = json.loads((evaluations / "4.eval.json").read_text())
    assert saved["scene"] == metrics
