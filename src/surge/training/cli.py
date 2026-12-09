import argparse
import os
from pathlib import Path

import cfgx
import torch
import torch.distributed as dist

from .logging import setup_logging
from .trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train a SurGe model.")
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--workspace", "-w", type=Path, required=True)
    parser.add_argument("--overrides", "-o", nargs="*", default=[])
    args = parser.parse_args()
    cfg = cfgx.load(*args.configs, overrides=args.overrides)

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank() if dist.is_initialized() else 0
    args.workspace.mkdir(parents=True, exist_ok=True)
    setup_logging(args.workspace, rank)
    if rank == 0:
        (args.workspace / "config.py").write_text(cfgx.dumps(cfg, format="ruff"))
    Trainer(cfg, args.workspace, device).train()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
