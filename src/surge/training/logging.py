import logging
import os
import sys
from pathlib import Path

from rich.logging import RichHandler


def setup_logging(workspace: Path, rank: int):
    debug = os.environ.get("DEBUG", "").lower() in {"1", "true"}
    if sys.stdout.isatty():
        console = RichHandler(rich_tracebacks=True)
        fmt = "%(message)s"
    else:
        console = logging.StreamHandler(sys.stdout)
        fmt = "[%(asctime)s %(levelname)s %(name)s] %(message)s"
    if rank or debug:
        fmt = f"[rank{rank}] {fmt}"
    if rank and not debug:
        console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter(fmt, datefmt="%d/%m/%y %H:%M:%S"))
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s,%(msecs)03d %(levelname)s %(name)s %(filename)s:%(lineno)d] %(message)s",
        datefmt="%d/%m/%y %H:%M:%S",
        handlers=[console, logging.FileHandler(workspace / f"train.{rank}.log")],
        force=True,
    )
    if debug:
        logging.getLogger("trainer").setLevel(logging.DEBUG)
    logging.captureWarnings(True)
    logging.getLogger("dinov2").setLevel(logging.WARNING)


def log_training(trainer, stats):
    trainer.log_scalars(
        {
            "loss": {"train": stats.loss},
            "criterion": {term: {"train": value} for term, value in stats.records.items()},
            "optim": {
                "total_grad_norm": stats.grad_norm,
                "non_finite_grad_retries": stats.non_finite_grad_retries,
                "lr": {group["name"]: group["lr"] for group in stats.param_groups},
            },
            "runtime": {
                "data_time": stats.data_time,
                "step_time": stats.step_time,
                "cuda_max_memory": stats.cuda_max_memory,
            },
        }
    )
