config = {
    "GTA-SfM": {
        "path": "data/gta_sfm",
        "index": ".train.txt",
        "label_type": "synthetic",
        "weight": 2.8,
        "fov_range_relative": (0.5, 1.0),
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
