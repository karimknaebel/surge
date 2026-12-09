from cfgx import compose, final

config = {
    "validation": {
        "interval": 4_000,
        "batch_size": final.micro_batch_size,
        "datasets": compose(
            {
                "Hypersim": {
                    "label_type": "synthetic",
                    "path": "data/hypersim",
                    "width": 1024,
                    "height": 768,
                    "index": ".test.txt",
                    "depth_unit": 1.0,
                    "has_sharp_boundary": True,
                    "segmentation": "segmentation.png",
                },
                "Structured3D": {
                    "label_type": "synthetic",
                    "path": "data/structured3d",
                    "width": 1280,
                    "height": 720,
                    "index": ".test.txt",
                    "depth_unit": 1.0,
                    "has_sharp_boundary": True,
                    "segmentation": "segmentation.png",
                },
                "BlendedMVS": {
                    "label_type": "sfm",
                    "path": "data/blended_mvs",
                    "width": 768,
                    "height": 576,
                    "index": ".val.txt",
                },
                "GTA-SfM": {
                    "label_type": "synthetic",
                    "path": "data/gta_sfm",
                    "width": 640,
                    "height": 480,
                    "index": ".test.txt",
                    "depth_unit": 1.0,
                    "has_sharp_boundary": True,
                },
            },
            "../../moge2_benchmarks.py",
        ),
    }
}
