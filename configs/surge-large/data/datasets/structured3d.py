config = {
    "Structured3D": {
        "path": "data/structured3d",
        "index": ".train_val.txt",
        "label_type": "synthetic",
        "weight": 4.8,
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
