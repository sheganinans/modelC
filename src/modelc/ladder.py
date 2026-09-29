"""Resumable protocol-v2 Model C training budget ladder."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.model import ModelC
from modelc.schedule import learning_rate, set_seed
from modelc.training_core import model_c_optimization_step
from modelc.prefetch import DeterministicExamplePrefetcher
from modelc.validation_v2 import full_validation, teacher_forced_validation


def _training_state_payload(
    *,
    model: ModelC,
    optimizer: torch.optim.Optimizer,
    stats: NormalizationStats,
    generator: np.random.Generator,
    step: int,
    seed: int,
    elapsed_s: float,
    optimization: dict[str, object],
    numpy_generator_state: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "seed": seed,
        "normalization": asdict(stats),
        "parameter_count": model.parameter_count,
        "elapsed_s": elapsed_s,
        "numpy_generator_state": (
            generator.bit_generator.state
            if numpy_generator_state is None
            else numpy_generator_state
        ),
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "optimization": optimization,
        "protocol_version": optimization.get("protocol_version", 2),
    }


def _checkpoint_payload(
    *,
    model: ModelC,
    optimizer: torch.optim.Optimizer,
    stats: NormalizationStats,
    generator: np.random.Generator,
    step: int,
    seed: int,
    elapsed_s: float,
    teacher_validation: dict[str, object],
    rollout_validation: dict[str, object],
    optimization: dict[str, object],
) -> dict[str, object]:
    payload = _training_state_payload(
        model=model,
        optimizer=optimizer,
        stats=stats,
        generator=generator,
        step=step,
        seed=seed,
        elapsed_s=elapsed_s,
        optimization=optimization,
    )
    payload.update(
        {
            "teacher_validation": teacher_validation,
            "full_validation_summary": rollout_validation,
            "checkpoint_selector": (
                "median complete-rollout periodic-position MSE across all "
                "validation trajectories"
            ),
        }
    )
    return payload


def _completed_log_records(log_path: Path, start_step: int) -> list[str]:
    """Return committed records, tolerating only a torn final write."""

    lines = log_path.read_text(encoding="utf-8").splitlines()
    completed = []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        if int(record["step"]) <= start_step:
            completed.append(line)
    return completed


def train_ladder(
    *,
    train_paths: tuple[Path, ...],
    validation_paths: tuple[Path, ...],
    stats: NormalizationStats,
    output_directory: Path,
    seed: int,
    milestones: tuple[int, ...],
    gradient_accumulation: int = 2,
    teacher_validation_frequency: int = 500,
    resume: bool = True,
    compile_model: bool = False,
    prefetch_workers: int = 0,
    prefetch_queue_depth: int = 4,
) -> Path:
    """Train through fixed milestones and select across the full validation split."""

    if not train_paths or not validation_paths:
        raise ValueError("training and validation paths are required")
    if len(validation_paths) != 30:
        raise ValueError("protocol v2 requires exactly 30 validation trajectories")
    if not milestones or tuple(sorted(set(milestones))) != milestones:
        raise ValueError("milestones must be positive, sorted, and unique")
    if milestones[0] < 1 or min(gradient_accumulation, teacher_validation_frequency) < 1:
        raise ValueError("step counts must be positive")
    if prefetch_workers < 0 or prefetch_queue_depth < 1:
        raise ValueError("prefetch workers cannot be negative and queue depth must be positive")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("protocol-v2 Model C training requires CUDA")

    @lru_cache(maxsize=16)
    def load_training_trajectory(path: Path) -> Trajectory:
        return Trajectory(path)

    output_directory.mkdir(parents=True, exist_ok=True)
    model = ModelC(checkpoint_processor=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate(0))
    generator = np.random.Generator(np.random.PCG64(seed))
    latest_candidates = sorted(output_directory.glob("step-*.pt")) if resume else []
    resume_path = output_directory / "resume.pt"
    checkpoint: dict[str, object] | None = None
    if latest_candidates:
        checkpoint = torch.load(
            latest_candidates[-1], map_location="cpu", weights_only=False
        )
    if resume and resume_path.exists():
        resume_checkpoint = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        if checkpoint is None or int(resume_checkpoint["step"]) > int(
            checkpoint["step"]
        ):
            checkpoint = resume_checkpoint
    start_step = 0
    elapsed_offset = 0.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.bit_generator.state = checkpoint["numpy_generator_state"]
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.random.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        start_step = int(checkpoint["step"])
        elapsed_offset = float(checkpoint["elapsed_s"])
    remaining_milestones = tuple(step for step in milestones if step > start_step)
    if not remaining_milestones:
        best_path = output_directory / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError("all milestones exist but best.pt is missing")
        return best_path

    best_path = output_directory / "best.pt"
    best_metric = float("inf")
    if best_path.exists():
        existing_best = torch.load(best_path, map_location="cpu", weights_only=False)
        best_metric = float(
            existing_best["full_validation_summary"][
                "median_periodic_position_mse_km2"
            ]
        )
    started = time.perf_counter()
    log_path = output_directory / "training.jsonl"
    if start_step and log_path.exists():
        completed_records = _completed_log_records(log_path, start_step)
        log_path.write_text(
            "\n".join(completed_records) + ("\n" if completed_records else ""),
            encoding="utf-8",
        )
    log_mode = "a" if start_step else "w"
    training_model = (
        torch.compile(model, backend="inductor", dynamic=True)
        if compile_model
        else model
    )
    optimization = {
        "protocol_version": "2.1" if (compile_model or prefetch_workers) else 2,
        "compile_model": compile_model,
        "prefetch_workers": prefetch_workers,
        "prefetch_queue_depth": prefetch_queue_depth,
    }
    last_teacher_validation: dict[str, object] | None = None
    segment_start = start_step
    with log_path.open(log_mode, encoding="utf-8") as log:
        for milestone in remaining_milestones:
            prefetcher = (
                DeterministicExamplePrefetcher(
                    train_paths=train_paths,
                    load_trajectory=load_training_trajectory,
                    generator=generator,
                    stats=stats,
                    total_examples=(milestone - segment_start)
                    * gradient_accumulation,
                    workers=prefetch_workers,
                    queue_depth=prefetch_queue_depth,
                )
                if prefetch_workers
                else None
            )
            try:
                for step in range(segment_start + 1, milestone + 1):
                    prepared_examples = (
                        prefetcher.take(gradient_accumulation)
                        if prefetcher is not None
                        else None
                    )
                    record: dict[str, object] = model_c_optimization_step(
                        model=training_model,
                        optimizer=optimizer,
                        train_paths=train_paths,
                        load_trajectory=load_training_trajectory,
                        generator=generator,
                        stats=stats,
                        device=device,
                        step=step,
                        learning_rate=learning_rate(step),
                        gradient_accumulation=gradient_accumulation,
                        prepared_examples=prepared_examples,
                    )
                    elapsed = elapsed_offset + time.perf_counter() - started
                    record["elapsed_s"] = elapsed
                    if step % teacher_validation_frequency == 0 or step == milestone:
                        last_teacher_validation = teacher_forced_validation(
                            model, validation_paths, stats, device=device
                        )
                        record["teacher_validation"] = last_teacher_validation
                    if step == milestone:
                        if prefetcher is not None and not prefetcher.complete:
                            raise RuntimeError(
                                "prefetch queue crossed a checkpoint boundary"
                            )
                        assert last_teacher_validation is not None
                        validation = full_validation(
                            model, validation_paths, stats, device=device
                        )
                        validation["step"] = step
                        validation["teacher_validation"] = last_teacher_validation
                        validation["optimization"] = optimization
                        validation_path = (
                            output_directory
                            / f"validation-step-{step:06d}.json"
                        )
                        validation_path.write_text(
                            json.dumps(validation, indent=2, sort_keys=True)
                            + "\n",
                            encoding="utf-8",
                        )
                        summary = validation["summary"]
                        record["full_validation_summary"] = summary
                        payload = _checkpoint_payload(
                            model=model,
                            optimizer=optimizer,
                            stats=stats,
                            generator=generator,
                            step=step,
                            seed=seed,
                            elapsed_s=elapsed,
                            teacher_validation=last_teacher_validation,
                            rollout_validation=summary,
                            optimization=optimization,
                        )
                        milestone_path = (
                            output_directory / f"step-{step:06d}.pt"
                        )
                        torch.save(payload, milestone_path)
                        metric = float(
                            summary["median_periodic_position_mse_km2"]
                        )
                        if metric < best_metric:
                            best_metric = metric
                            torch.save(payload, best_path)
                    record["optimization"] = optimization
                    log.write(json.dumps(record, sort_keys=True) + "\n")
                    log.flush()
                    if (
                        step % teacher_validation_frequency == 0
                        and step != milestone
                    ):
                        numpy_generator_state = (
                            prefetcher.consumed_generator_state
                            if prefetcher is not None
                            else generator.bit_generator.state
                        )
                        resume_payload = _training_state_payload(
                            model=model,
                            optimizer=optimizer,
                            stats=stats,
                            generator=generator,
                            step=step,
                            seed=seed,
                            elapsed_s=elapsed,
                            optimization=optimization,
                            numpy_generator_state=numpy_generator_state,
                        )
                        temporary_resume_path = resume_path.with_suffix(
                            ".pt.tmp"
                        )
                        torch.save(resume_payload, temporary_resume_path)
                        temporary_resume_path.replace(resume_path)
            finally:
                if prefetcher is not None:
                    prefetcher.close()
            segment_start = milestone
    return best_path
