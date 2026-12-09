config = {
    "Waymo": {
        "path": "data/waymo",
        "index": ".index.txt",
        "label_type": "lidar",
        "weight": 6.4,
        "fov_range_relative": (0.5, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "dof"),
    },
}
