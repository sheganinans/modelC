"""Shared deterministic Model C optimization primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from modelc.dataset.schema import GraphExample, NormalizationStats, Trajectory
from modelc.model import ModelC


@dataclass(frozen=True, slots=True)
class TrainingExampleSpec:
    path: Path
    end_index: int


def draw_training_example_spec(
    train_paths: tuple[Path, ...],
    load_trajectory: Callable[[Path], Trajectory],
    generator: np.random.Generator,
) -> TrainingExampleSpec:
    """Draw one training path and valid target index in the frozen RNG order."""

    path = train_paths[int(generator.integers(len(train_paths)))]
    trajectory = load_trajectory(path)
    choices = trajectory.example_end_indices
    end_index = int(generator.integers(choices.start, choices.stop))
    return TrainingExampleSpec(path=path, end_index=end_index)


def prepare_training_example(
    spec: TrainingExampleSpec,
    load_trajectory: Callable[[Path], Trajectory],
    stats: NormalizationStats,
) -> GraphExample:
    """Build immutable CPU graph features and targets for one drawn example."""

    return load_trajectory(spec.path).graph_example(spec.end_index, stats)


def model_c_optimization_step(
    *,
    model: ModelC,
    optimizer: torch.optim.Optimizer,
    train_paths: tuple[Path, ...],
    load_trajectory: Callable[[Path], Trajectory],
    generator: np.random.Generator,
    stats: NormalizationStats,
    device: torch.device,
    step: int,
    learning_rate: float,
    gradient_accumulation: int,
    velocity_noise_std_m_s: float = 0.0,
    field_noise_std_v_m: float = 0.0,
    prepared_examples: tuple[GraphExample, ...] | None = None,
    profile_stages: bool = False,
) -> dict[str, float | int]:
    """Apply one effective-batch optimizer update and return loss components."""

    def synchronize() -> None:
        if profile_stages and device.type == "cuda":
            torch.cuda.synchronize(device)

    step_started = perf_counter()
    preparation_started = perf_counter()
    if prepared_examples is None:
        prepared_examples = tuple(
            prepare_training_example(
                draw_training_example_spec(train_paths, load_trajectory, generator),
                load_trajectory,
                stats,
            )
            for _ in range(gradient_accumulation)
        )
    elif len(prepared_examples) != gradient_accumulation:
        raise ValueError("prepared example count must equal gradient accumulation")
    preparation_seconds = perf_counter() - preparation_started
    model.train()
    optimizer.zero_grad(set_to_none=True)
    acceleration_loss_total = 0.0
    field_loss_total = 0.0
    transfer_seconds = 0.0
    forward_seconds = 0.0
    backward_seconds = 0.0
    for example in prepared_examples:
        synchronize()
        transfer_started = perf_counter()
        nodes = torch.from_numpy(example.node_features).to(device)
        particle_count = len(example.particle_acceleration_target)
        if velocity_noise_std_m_s > 0.0:
            noise = torch.randn(
                particle_count, device=device, dtype=nodes.dtype
            ) * (velocity_noise_std_m_s / stats.velocity_std_m_s)
            nodes[:particle_count, 6] += noise
        if field_noise_std_v_m > 0.0:
            noise = torch.randn(
                len(example.field_target), device=device, dtype=nodes.dtype
            ) * (field_noise_std_v_m / stats.electric_field_std_v_m)
            nodes[particle_count:, 14] += noise
        edge_features = torch.from_numpy(example.graph.edge_features).to(device)
        edge_index = torch.from_numpy(example.graph.edge_index).to(device)
        acceleration_target = torch.from_numpy(
            example.particle_acceleration_target
        ).to(device)
        field_target = torch.from_numpy(example.field_target).to(device)
        synchronize()
        transfer_seconds += perf_counter() - transfer_started
        forward_started = perf_counter()
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = model(nodes, edge_features, edge_index)
            acceleration_loss = F.mse_loss(
                output[:particle_count, 0], acceleration_target
            )
            field_loss = F.mse_loss(output[particle_count:, 1], field_target)
        loss = (acceleration_loss + field_loss) / gradient_accumulation
        synchronize()
        forward_seconds += perf_counter() - forward_started
        backward_started = perf_counter()
        loss.backward()
        synchronize()
        backward_seconds += perf_counter() - backward_started
        acceleration_loss_total += float(acceleration_loss.detach())
        field_loss_total += float(field_loss.detach())
    optimizer_started = perf_counter()
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    optimizer.step()
    synchronize()
    optimizer_seconds = perf_counter() - optimizer_started
    record: dict[str, float | int] = {
        "step": step,
        "acceleration_loss": acceleration_loss_total / gradient_accumulation,
        "field_loss": field_loss_total / gradient_accumulation,
        "learning_rate": learning_rate,
    }
    if profile_stages:
        record.update(
            {
                "preparation_seconds": preparation_seconds,
                "transfer_seconds": transfer_seconds,
                "forward_seconds": forward_seconds,
                "backward_seconds": backward_seconds,
                "optimizer_seconds": optimizer_seconds,
                "profiled_step_seconds": perf_counter() - step_started,
            }
        )
    return record
