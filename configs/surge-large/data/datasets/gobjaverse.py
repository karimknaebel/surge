config = {
    "G-Objaverse": {
        "path": "data/gobjaverse",
        "index": ".index.txt",
        "label_type": "synthetic",
        "weight": 4.8,
        "fov_range_relative": (0.7, 1.0),
        "center_augmentation": 0.25,
        "image_augmentation": (
            "flipping",
            "jittering",
            "jpeg_loss",
            "blurring",
            "shot_noise",
        ),
    },
}
