config = {
    "ARKitScenes": {
        "path": "data/arkit_scenes",
        "index": ".index.txt",
        "label_type": "sfm",
        "weight": 8.6,
        "fov_range_relative": (0.5, 1.0),
        "center_augmentation": 0.5,
        "image_augmentation": ("flipping", "jittering", "jpeg_loss", "blurring", "dof"),
    },
}
