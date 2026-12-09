from cfgx import final, include

config = (
    "./model.py",
    {
        "seed": 0,
        "steps": 120_000,  # Full schedule across all three stages
        "max_steps": 96_000,
        "global_batch_size": 128,
        "micro_batch_size": 8,  # Fits on an H100 96GB
        "data": {
            "datasets": include("./data/all.py"),
            "aspect_ratio_range": (0.5, 2.0),
            "input_area_range": (512**2, 512**2),
            "input_area_distribution": {"type": "uniform"},
            "output_area_range": (512**2, 512**2),
            "output_area_distribution": {"type": "uniform"},
            "output_area_max_probability": 0.0,
            "output_size_multiple": 16,
            "clamp_max_depth": 1000.0,
            "center_augmentation": 0.5,
            "fov_range_absolute": (1, 179),
            "fov_range_relative": (0.01, 1.0),
        },
        "criterion": {"type": "partial:surge_criterion"},
        "base_lr": 0.0003,
        "optimizer": {
            "lr": final.base_lr * (final.global_batch_size / 128) ** 0.5,
            "backbone_lr": final.optimizer.lr * 0.1,
            "weight_decay": 0.01,
        },
        "lr_schedule": {
            "type": "partial:rsqrt_schedule",
            "total_steps": final.steps,
            "warmup_steps": final.steps.map(lambda steps: min(1_000, steps // 20)),
            "cooldown_steps": final.steps // 10,
            "timescale": 2_400,  # Inverse-square-root decay timescale in optimizer steps
            "min_lr_factor": 0.01,
        },
        "backbone_frozen_steps": final.lr_schedule.warmup_steps,
        "grad_clip": 1.0,
        "mixed_precision": "bf16",
        "head_precision": "fp16",
        "allow_tf32": True,
        "gradient_checkpointing": False,
        "compile": True,
        "logging": {"interval": 10},
        "checkpointing": {"interval": 500, "keep_steps": [96_000, 108_000]},
    },
    "./data/validation.py",
)
