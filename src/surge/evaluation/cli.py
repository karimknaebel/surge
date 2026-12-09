import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import cfgx
import torch
from trainloop.utils import key_average

from surge import SurGe
from surge.inference import DEFAULT_CHECKPOINT, parse_forward_output_area, predict_sample
from surge.utils.metadata import collect_metadata

from .dataloader import EvalDataLoaderPipeline
from .metrics import compute_metrics
from .progress import EvaluationProgress


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SurGe on the MoGe-2 benchmarks.")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Trainloop weight file, Hugging Face model directory, or Hub ID.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/moge2_benchmarks.py"),
        help="Python cfgx benchmark configuration (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval_output/surge.json"),
        help="Destination for aggregate JSON metrics.",
    )
    parser.add_argument(
        "--forward-output-area",
        type=parse_forward_output_area,
        default="max",
        metavar="PIXELS|min|max",
        help="Approximate forward-pass area in pixels, or a training range endpoint (default: %(default)s).",
    )
    parser.add_argument(
        "--device",
        help="Torch inference device. Defaults to the PyTorch build's accelerator, or CPU.",
    )
    parser.add_argument("--fp16", action="store_true", help="Use float16 autocast for inference.")
    return parser.parse_args()


def evaluate(
    model: SurGe,
    config: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    forward_output_area: int | Literal["min", "max"] = "max",
    fp16: bool = False,
) -> dict:
    device = next(model.parameters()).device
    meta = collect_metadata(device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_metrics = {}

    def write_output():
        output_path.write_text(json.dumps(all_metrics | {"_meta": meta}, indent=2) + "\n")

    write_output()
    with EvaluationProgress(len(config)) as progress:
        for benchmark_name, benchmark_config in config.items():
            metrics = []
            with progress.dataset(benchmark_name) as task:
                with EvalDataLoaderPipeline(**benchmark_config) as data:
                    progress.start_samples(task, len(data))
                    for _ in range(len(data)):
                        sample = {
                            key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in data.get().items()
                        }
                        if device.type != "cpu":
                            torch.accelerator.synchronize(device)
                        start = perf_counter()
                        prediction, _ = predict_sample(
                            model,
                            sample["image"],
                            fp16=fp16,
                            forward_output_area=forward_output_area,
                        )
                        if device.type != "cpu":
                            torch.accelerator.synchronize(device)
                        inference_s = perf_counter() - start
                        sample_metrics = compute_metrics(prediction, sample)
                        sample_metrics["runtime"] = {"inference_s": inference_s}
                        metrics.append(sample_metrics)
                        progress.advance_sample(task)
                all_metrics[benchmark_name] = key_average(metrics)
                write_output()
        meta["finished_at"] = datetime.now().astimezone().replace(microsecond=0).isoformat()
        write_output()
    return all_metrics


def main() -> None:
    args = parse_args()
    config = cfgx.load(args.config)
    device = (
        torch.device(args.device)
        if args.device is not None
        else torch.accelerator.current_accelerator() or torch.device("cpu")
    )
    model = SurGe.from_pretrained(args.checkpoint).to(device)
    evaluate(
        model,
        config,
        args.output,
        forward_output_area=args.forward_output_area,
        fp16=args.fp16,
    )


if __name__ == "__main__":
    main()
