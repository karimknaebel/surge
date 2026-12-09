config = {
    "Ken Burns": {
        "path": "data/ken_burns",
        "index": ".index.txt",
        "label_type": "synthetic",
        "weight": 1.6,
        "fov_range_relative": (0.75, 1.0),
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
