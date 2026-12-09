from cfgx import final

config = {
    "model": {
        "type": "SurGe",
        "pretrained": None,
        "trained_output_area_range": final.data.output_area_range,
        "concat_uv": True,
        "encoder": {
            "type": "DINOv2Encoder",
            "backbone": "dinov2_vitl14",
            "pretrained": True,
            "intermediate_layers": [5, 11, 17, 23],
            "reduction": "sum",
            "dim_out": 1024,
        },
        "points_head": {
            "type": "NAD",
            "dim_in": [1026, 2, 2, 2, 2],
            "dim_out": [None, None, None, None, 3],
            "embed_dim": [1024, 512, 256, 128, 64],
            "depth": [3, 3, 3, 3, 3],
            "head_dim": 64,
            "kernel_size": 9,
            "mlp_ratio": 4.0,
            "norm_layer": None,
            "qk_norm": True,
            "rope": True,
            "upsample_mode": "conv_transpose",
            "upsample_refine_kernel_size": 3,
            "upsample_refine_padding_mode": "replicate",
        },
        "remap_output": "exp",
    },
}
