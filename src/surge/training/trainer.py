import math
import os
import random
import shlex
from contextlib import contextmanager
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from specbuild import REGISTRY, build
from torch.nn.parallel import DistributedDataParallel
from trainloop import (
    BaseHook,
    BaseTrainer,
    CheckpointingHook,
    CUDAMaxMemoryHook,
    EMAHook,
    JSONLHook,
    ProgressHook,
    StatsHook,
    WandbHook,
)

from surge.utils.metadata import collect_metadata

from . import criterion  # noqa: F401
from .dataloader_process import ProcessTrainDataLoaderPipeline
from .logging import log_training
from .validation import ValidationHook


class Trainer(BaseTrainer):
    def __init__(self, cfg, workspace, device):
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        accumulation, remainder = divmod(cfg["global_batch_size"], self.world_size * cfg["micro_batch_size"])
        if remainder:
            raise ValueError(
                f"global_batch_size ({cfg['global_batch_size']}) must be divisible by "
                f"world size ({self.world_size}) × micro_batch_size ({cfg['micro_batch_size']})"
            )
        super().__init__(
            max_steps=cfg.get("max_steps", cfg["steps"]),
            workspace=workspace,
            device=device,
            mixed_precision=cfg["mixed_precision"],
            gradient_accumulation_steps=accumulation,
            grad_clip=cfg["grad_clip"],
            max_non_finite_grad_retries=25,
        )
        self.cfg = cfg
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.set_seed()
        configure_cuda(cfg["allow_tf32"])
        self.criterion = build(cfg["criterion"])
        self.head_dtype = {None: None, "fp16": torch.float16, "bf16": torch.bfloat16}[cfg["head_precision"]]
        self.log_startup()

    def forward(self, batch):
        batch = {
            k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        output = self.model(
            batch["image"],
            output_size=batch["depth"].shape[-2:],
            head_autocast_dtype=self.head_dtype,
        )
        return self.criterion(output["points"], batch)

    def build_model(self):
        self.logger.info("Building model %s", self.cfg["model"]["type"])
        with rank0_first(self):
            model = build(self.cfg["model"], recursive=False)
        self.logger.debug("%s", model)
        self.logger.info(
            "Model parameters %s total, %s trainable",
            f"{sum(p.numel() for p in model.parameters()):,}",
            f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        )
        model.to(self.device)
        if self.cfg["gradient_checkpointing"]:
            model.enable_gradient_checkpointing()
        if self.cfg["compile"]:
            model.enable_compile()
        if self.world_size > 1:
            model = DistributedDataParallel(model, device_ids=[self.device.index])
        return model

    def build_data_loader(self):
        with ProcessTrainDataLoaderPipeline(self.cfg["data"], self.cfg["micro_batch_size"]) as pipeline:
            while True:
                yield pipeline.get()

    def build_optimizer(self):
        cfg = self.cfg["optimizer"]
        groups = {}
        for name, param in self.unwrapped_model.named_parameters():
            if param.requires_grad:
                backbone = name.startswith("encoder.backbone.")
                decay = param.ndim > 1 and not name.endswith(".bias")
                groups.setdefault((backbone, decay), []).append(param)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": params,
                    "name": ("backbone" if backbone else "head") + ("" if decay else "_nowd"),
                    "lr": cfg["backbone_lr"] if backbone else cfg["lr"],
                    "weight_decay": cfg["weight_decay"] if decay else 0.0,
                }
                for (backbone, decay), params in groups.items()
            ],
            fused=True,
        )
        self.logger.info(
            "Optimizer groups %s",
            ", ".join(
                f"{group['name']}={sum(p.numel() for p in group['params']):,}" for group in optimizer.param_groups
            ),
        )
        return optimizer

    def build_lr_scheduler(self):
        head = build(self.cfg["lr_schedule"])
        backbone = partial(head, frozen_steps=self.cfg["backbone_frozen_steps"])
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            [backbone if group["name"].startswith("backbone") else head for group in self.optimizer.param_groups],
        )

    def build_grad_scaler(self):
        return torch.amp.GradScaler(
            self.device.type,
            enabled=torch.float16 in (self.head_dtype, self.mixed_precision),
        )

    def build_hooks(self):
        hooks = [
            CUDAMaxMemoryHook(),
            ProgressHook(),
            StatsHook(log_training, **self.cfg["logging"]),
            JSONLHook(),
            WandbHook(project="surge", config=self.cfg),
        ]
        if "ema" in self.cfg:
            hooks.append(EMAHook(**self.cfg["ema"]))
        hooks.append(CheckpointingHook(**self.cfg["checkpointing"]))
        if self.cfg.get("validation"):
            hooks.append(ValidationHook(**self.cfg["validation"]))
        if self.max_non_finite_grad_retries is not None and self.grad_clip is not None:
            hooks.append(NonFiniteGradNormHook(self.max_non_finite_grad_retries))
        return hooks

    def state_dict(self):
        return super().state_dict() | {"config": self.cfg}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.set_seed()

    def set_seed(self):
        key = f"seed={self.cfg['seed']}:rank={self.rank}:step={self.step}"
        seed = random.Random(key).randint(0, 2**32 - 1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.logger.info("RNG seed %d (%s)", seed, key)

    def log_startup(self):
        metadata = collect_metadata(self.device)
        self.logger.info("Host %s (PID %d)", metadata["hostname"], os.getpid())
        if job_id := os.environ.get("SLURM_JOB_ID"):
            self.logger.info("Slurm job %s", job_id)
        self.logger.info("Command %s", shlex.join(metadata["command"]))
        self.logger.info("Workspace %s", self.workspace)
        if metadata["git"]["commit"]:
            self.logger.info(
                "Git %s (%s)",
                metadata["git"]["commit"],
                "dirty" if metadata["git"]["dirty"] else "clean",
            )
        self.logger.info(
            "Rank %d of %d on %s (%s)",
            self.rank,
            self.world_size,
            self.device,
            metadata["gpu"],
        )
        self.logger.info(
            "Global batch size %d (%d images × %d ranks × %d accumulation steps)",
            self.cfg["global_batch_size"],
            self.cfg["micro_batch_size"],
            self.world_size,
            self.gradient_accumulation_steps,
        )
        self.logger.info(
            "Precision %s (decoder %s), TF32 %s",
            self.cfg["mixed_precision"],
            self.cfg["head_precision"],
            "enabled" if self.cfg["allow_tf32"] else "disabled",
        )


class NonFiniteGradNormHook(BaseHook):
    def __init__(self, max_consecutive_non_finite_steps: int):
        assert max_consecutive_non_finite_steps >= 0
        self.max_consecutive_non_finite_steps = max_consecutive_non_finite_steps
        self.consecutive_non_finite_steps = 0

    def on_after_step(self, trainer: BaseTrainer):
        grad_norm = trainer.step_info["grad_norm"]
        if torch.isfinite(grad_norm):
            self.consecutive_non_finite_steps = 0
            return

        self.consecutive_non_finite_steps += 1
        if self.consecutive_non_finite_steps > self.max_consecutive_non_finite_steps:
            raise RuntimeError(
                f"Non-finite grad norm detected for {self.consecutive_non_finite_steps} "
                f"consecutive steps at step {trainer.step}: {grad_norm}"
            )


@contextmanager
def rank0_first(trainer):
    if trainer.rank:
        dist.barrier()
    yield
    if trainer.world_size > 1 and trainer.rank == 0:
        dist.barrier()


def configure_cuda(allow_tf32: bool):
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.fp32_precision = "tf32" if allow_tf32 else "ieee"
    torch.backends.cudnn.fp32_precision = "tf32" if allow_tf32 else "ieee"
    torch.backends.cuda.enable_cudnn_sdp(False)


@REGISTRY.register()
def rsqrt_schedule(step, *, total_steps, warmup_steps, cooldown_steps, timescale, min_lr_factor, frozen_steps=0):
    if step < frozen_steps:
        return 0.0
    if step < frozen_steps + warmup_steps:
        return (step - frozen_steps + 1) / (warmup_steps + 1) / math.sqrt(1 + frozen_steps / timescale)
    cooldown_start = total_steps - cooldown_steps
    if step < cooldown_start or not cooldown_steps:
        return 1 / math.sqrt(1 + (step - warmup_steps) / timescale)
    anchor = 1 / math.sqrt(1 + (cooldown_start - 1 - warmup_steps) / timescale)
    progress = min(1.0, (step - cooldown_start + 1) / cooldown_steps)
    return min_lr_factor + (anchor - min_lr_factor) * (1 - math.sqrt(progress))
