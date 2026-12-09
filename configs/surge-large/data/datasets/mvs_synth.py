config = {
    "MVS-Synth": {
        "path": "data/mvs_synth",
        "index": ".index.txt",
        "label_type": "synthetic",
        "weight": 1.2,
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
