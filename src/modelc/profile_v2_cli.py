"""Profile protocol-v2.1 eager Model C training stages from a frozen checkpoint."""

from __future__ import annotations

import argparse
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.model import ModelC
from modelc.schedule import learning_rate
from modelc.prefetch import DeterministicExamplePrefetcher
from modelc.training_core import model_c_optimization_step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup-updates", type=int, default=10)
    parser.add_argument("--profile-updates", type=int, default=100)
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--prefetch-workers", type=int, default=0)
    parser.add_argument("--prefetch-queue-depth", type=int, default=4)
    args = parser.parse_args()
    if min(args.warmup_updates, args.profile_updates) < 1:
        parser.error("update counts must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("v2.1 profiling requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stats = NormalizationStats(**checkpoint["normalization"])
    train_paths = tuple(sorted((args.dataset_root / "train").glob("*.npz")))

    @lru_cache(maxsize=16)
    def load_trajectory(path: Path) -> Trajectory:
        return Trajectory(path)

    model = ModelC(checkpoint_processor=True).to(device)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate(0))
    optimizer.load_state_dict(checkpoint["optimizer"])
    generator = np.random.Generator(np.random.PCG64())
    generator.bit_generator.state = checkpoint["numpy_generator_state"]
    random.setstate(checkpoint["python_random_state"])
    np.random.set_state(checkpoint["numpy_random_state"])
    torch.random.set_rng_state(checkpoint["torch_rng_state"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    start_step = int(checkpoint["step"])
    training_model = (
        torch.compile(model, backend="inductor", dynamic=True)
        if args.compile_model
        else model
    )
    warmup_started = time.perf_counter()
    prefetcher = (
        DeterministicExamplePrefetcher(
            train_paths=train_paths,
            load_trajectory=load_trajectory,
            generator=generator,
            stats=stats,
            total_examples=(args.warmup_updates + args.profile_updates) * 2,
            workers=args.prefetch_workers,
            queue_depth=args.prefetch_queue_depth,
        )
        if args.prefetch_workers
        else None
    )
    for offset in range(1, args.warmup_updates + 1):
        prepared_examples = prefetcher.take(2) if prefetcher is not None else None
        model_c_optimization_step(
            model=training_model,
            optimizer=optimizer,
            train_paths=train_paths,
            load_trajectory=load_trajectory,
            generator=generator,
            stats=stats,
            device=device,
            step=start_step + offset,
            learning_rate=learning_rate(start_step + offset),
            gradient_accumulation=2,
            prepared_examples=prepared_examples,
        )
    torch.cuda.synchronize(device)
    warmup_wall_seconds = time.perf_counter() - warmup_started
    records: list[dict[str, float | int]] = []
    profiled_started = time.perf_counter()
    for offset in range(1, args.profile_updates + 1):
        step = start_step + args.warmup_updates + offset
        prefetch_wait_started = time.perf_counter()
        prepared_examples = prefetcher.take(2) if prefetcher is not None else None
        prefetch_wait_seconds = time.perf_counter() - prefetch_wait_started
        record = model_c_optimization_step(
            model=training_model,
            optimizer=optimizer,
            train_paths=train_paths,
            load_trajectory=load_trajectory,
            generator=generator,
            stats=stats,
            device=device,
            step=step,
            learning_rate=learning_rate(step),
            gradient_accumulation=2,
            prepared_examples=prepared_examples,
            profile_stages=True,
        )
        record["prefetch_wait_seconds"] = prefetch_wait_seconds
        records.append(record)
    torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - profiled_started
    if prefetcher is not None:
        prefetcher.close()
    timing_keys = (
        "preparation_seconds",
        "transfer_seconds",
        "forward_seconds",
        "backward_seconds",
        "optimizer_seconds",
        "profiled_step_seconds",
    )
    if args.prefetch_workers:
        timing_keys = ("prefetch_wait_seconds",) + timing_keys
    medians = {
        key: float(np.median([float(record[key]) for record in records]))
        for key in timing_keys
    }
    stage_total = sum(
        medians[key]
        for key in timing_keys
        if key != "profiled_step_seconds"
    )
    result = {
        "checkpoint_step": start_step,
        "variant": (
            ("compiled_dynamic" if args.compile_model else "eager")
            + (f"_prefetch_{args.prefetch_workers}" if args.prefetch_workers else "")
        ),
        "prefetch_workers": args.prefetch_workers,
        "prefetch_queue_depth": args.prefetch_queue_depth,
        "warmup_wall_seconds": warmup_wall_seconds,
        "warmup_updates": args.warmup_updates,
        "profile_updates": args.profile_updates,
        "wall_seconds": wall_seconds,
        "updates_per_second": args.profile_updates / wall_seconds,
        "median_seconds": medians,
        "median_stage_fraction": {
            key.removesuffix("_seconds"): medians[key] / stage_total
            for key in timing_keys
            if key != "profiled_step_seconds"
        },
        "records": records,
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
