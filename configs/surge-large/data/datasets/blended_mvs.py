config = {
    "BlendedMVS": {
        "path": "data/blended_mvs",
        "index": ".train.txt",
        "label_type": "sfm",
        "weight": 12.0,
        "fov_range_relative": (0.5, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "dof"),
    },
}
