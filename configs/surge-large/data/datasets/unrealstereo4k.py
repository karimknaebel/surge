config = {
    "UnrealStereo4K": {
        "path": "data/unrealstereo4k",
        "index": ".train.txt",
        "label_type": "synthetic",
        "weight": 1.6,
        "fov_range_relative": (0.33, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": (
            "flipping",
            "jittering",
            "jpeg_loss",
            "blurring",
            "shot_noise",
            "dof",
        ),
    },
}
