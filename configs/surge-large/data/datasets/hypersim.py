config = {
    "Hypersim": {
        "path": "data/hypersim",
        "index": ".train_val.txt",
        "label_type": "synthetic",
        "weight": 5.0,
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
