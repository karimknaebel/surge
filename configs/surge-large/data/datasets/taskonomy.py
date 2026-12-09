config = {
    "Taskonomy": {
        "path": "data/taskonomy",
        "index": ".index.txt",
        "label_type": "sfm",
        "weight": 14.1,
        "fov_range_relative": (0.75, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "dof"),
    },
}
