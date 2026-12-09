config = {
    "MegaDepth": {
        "path": "data/mega_depth",
        "index": ".index.txt",
        "label_type": "sfm",
        "weight": 5.6,
        "fov_range_relative": (0.5, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "dof"),
    },
}
