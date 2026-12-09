from cfgx import include, replace

config = (
    "./stage2_high_resolution.py",
    {
        "max_steps": 120_000,
        "data": {"datasets": replace(include("./data/high_quality.py"))},
    },
)
