# Example fine-tuning config. Replace Virtual KITTI 2 with your own dataset(s).
# We haven't tested this recipe. Treat these settings as a starting point and tune
# the learning rate, step count, and resolution for your dataset and task.
from cfgx import delete, replace, value

config = (
    "../../configs/surge-large/stage2_high_resolution.py",
    {
        "model": {"pretrained": "karimknaebel/surge-large"},
        "steps": 12_000,
        "max_steps": delete,
        "data": {
            "datasets": replace(
                {
                    "Virtual KITTI 2": {
                        "path": "data/virtual_kitti_2",
                        "label_type": "synthetic",
                        "depth_unit": 1.0,
                        "index": ".train.txt",
                        "weight": 1.0,
                        "fov_range_relative": (0.75, 1.0),
                        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "shot_noise", "dof"),
                    },
                }
            ),
            # We recommend these resolution settings for new training runs, including fine-tuning.
            "input_area_range": (256**2, 2048**2),
            "input_area_distribution": {"type": "log_beta", "alpha": 3.0, "beta": 2.0},
            "max_input_output_area_ratio": 4.0,
            "output_area_distribution": {"type": "log_uniform"},
            "output_area_max_probability": 0.8,
        },
        "base_lr": value / 10,
        "backbone_frozen_steps": 0,
        "checkpointing": {"keep_steps": delete},
        "validation": {
            "extra_steps": [0],
            "datasets": replace(
                {
                    "Virtual KITTI 2": {
                        "path": "data/virtual_kitti_2",
                        "label_type": "synthetic",
                        "depth_unit": 1.0,
                        "index": ".val.txt",
                        "width": 750,
                        "height": 375,
                        "has_sharp_boundary": True,
                    },
                }
            ),
        },
    },
)
