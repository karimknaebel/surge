config = (
    "./stage1_base_resolution.py",
    {
        "max_steps": 108_000,
        "micro_batch_size": 4,  # Fits on an H100 96GB
        "data": {
            "input_area_range": (512**2, 960**2),
            "output_area_range": (512**2, 2802 * 16 * 16),
        },
    },
)
