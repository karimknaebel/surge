config = {
    "Synthia-AL": {
        "path": "data/synthia_al",
        "index": ".index.txt",
        "label_type": "synthetic",
        "weight": 1.1,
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
