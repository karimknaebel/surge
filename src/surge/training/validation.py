import json
from datetime import datetime
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
import utils3d
from humanize import naturaldelta
from trainloop import BaseHook, EMAHook
from trainloop.utils import flatten_nested_dict, key_average, set_nested_dict

from surge.evaluation.dataloader import EvalDataLoaderPipeline
from surge.evaluation.metrics import compute_metrics
from surge.inference import predict_batch
from surge.utils.metadata import collect_metadata


class ValidationHook(BaseHook):
    def __init__(self, interval, datasets, batch_size=1, fp16=False, extra_steps=()):
        self.interval = interval
        self.datasets = datasets
        self.batch_size = batch_size
        self.fp16 = fp16
        self.extra_steps = set(extra_steps)

    def on_before_train(self, trainer):
        self.model = next(
            (hook.ema_model for hook in trainer.hooks if isinstance(hook, EMAHook)),
            trainer.model,
        )
        if trainer.step == 0 and 0 in self.extra_steps:
            self.run_validation(trainer)

    def on_after_step(self, trainer):
        if trainer.step % self.interval == 0 or trainer.step == trainer.max_steps or trainer.step in self.extra_steps:
            self.run_validation(trainer)

    def run_validation(self, trainer):
        trainer.logger.info("Starting validation at training step %d", trainer.step)
        start = perf_counter()
        metadata = collect_metadata(trainer.device, include_git=False) if trainer.rank == 0 else {}
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.random.fork_rng(devices=[trainer.device] if trainer.device.type == "cuda" else []):
                metrics = {name: self.validate(trainer, name, config) for name, config in self.datasets.items()}
        finally:
            self.model.train(was_training)

        if trainer.rank == 0:
            metadata["finished_at"] = datetime.now().astimezone().replace(microsecond=0).isoformat()
            path = trainer.workspace / "evaluations" / f"{trainer.step}.eval.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = path.with_suffix(".json.tmp")
            try:
                temp_path.write_text(json.dumps(metrics | {"_meta": metadata}, indent=2) + "\n", encoding="utf-8")
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
            trainer.logger.info(
                "Finished validation at training step %d in %s. Saved evaluation to %s",
                trainer.step,
                naturaldelta(perf_counter() - start),
                path,
            )

    def validate(self, trainer, name, config):
        trainer.logger.info("Validating on %s", name)
        start = perf_counter()
        records = []
        with (
            EvalDataLoaderPipeline(
                **config,
                batch_size=self.batch_size,
                world_size=trainer.world_size,
                rank=trainer.rank,
            ) as pipeline,
            torch.inference_mode(),
        ):
            num_batches = len(pipeline)
            for batch_num in range(1, num_batches + 1):
                records.extend(self.validate_step(trainer, pipeline.get()))
                trainer.logger.info("Validation %s batch %d/%d", name, batch_num, num_batches)
            if num_batches == 0 and trainer.world_size > 1:
                # The first DDP forward can synchronize buffers even in inference mode.
                self.model(
                    torch.zeros(1, 3, 224, 224, device=trainer.device),
                    output_size=(224, 224),
                )

        if trainer.world_size > 1:
            gathered = [None] * trainer.world_size if trainer.rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if trainer.rank:
                return
            records = [record for shard in gathered for record in shard]
        result = key_average(records)
        trainer.logger.info(
            "Finished validation on %s at step %d in %s (images=%d, loss=%s)",
            name,
            trainer.step,
            naturaldelta(perf_counter() - start),
            len(records),
            f"{result['loss']:.4f}" if "loss" in result else "n/a",
        )
        scalars = {}
        for path, value in flatten_nested_dict(result).items():
            set_nested_dict(scalars, (*path, f"val.{name}"), value)
        trainer.log_scalars(scalars)
        return result.get("metric", {})

    def validate_step(self, trainer, batch):
        batch = {k: v.to(trainer.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        prediction, native = predict_batch(
            trainer.unwrap(self.model),
            batch["image"],
            _model=self.model,
            fp16=self.fp16,
            return_native_points=True,
        )
        records = [
            {
                "metric": compute_metrics(
                    {k: v[i] for k, v in prediction.items()},
                    {k: v[i] for k, v in batch.items()},
                )
            }
            for i in range(len(native))
        ]

        target = {k: batch[k] for k in ("depth", "depth_mask", "edge_mask", "intrinsics", "label_type")}
        size = native.shape[1:3]
        if target["depth"].shape[-2:] != size:
            target["depth"], target["depth_mask"] = utils3d.pt.masked_nearest_resize(
                target["depth"], mask=target["depth_mask"], size=size
            )
            target["edge_mask"] = F.interpolate(target["edge_mask"][:, None].float(), size, mode="nearest")[:, 0].bool()

        for i, record in enumerate(records):
            if target["label_type"][i] != "invalid" and target["depth_mask"][i].any():
                loss, terms = trainer.criterion(native[i : i + 1], {k: v[i : i + 1] for k, v in target.items()})
                record.update(loss=loss.item(), criterion=terms)
        return records
