"""Complete autoregressive Model C rollout from eight ground-truth snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from modelc.dataset.graph import periodic_radius_graph
from modelc.dataset.periodic import wrap_positions
from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.model import ModelC


@dataclass(frozen=True, slots=True)
class Rollout:
    case_id: str
    times_s: np.ndarray
    unwrapped_positions_m: np.ndarray
    wrapped_positions_m: np.ndarray
    electric_field_v_m: np.ndarray
    graph_build_seconds: float
    inference_seconds: float
    integration_seconds: float


def _node_features(
    position_history_m: np.ndarray,
    field_history_v_m: np.ndarray,
    times_s: np.ndarray,
    particle_weight: np.ndarray,
    stats: NormalizationStats,
) -> np.ndarray:
    intervals = np.diff(times_s)
    velocities = np.diff(position_history_m, axis=0) / intervals[:, None]
    particle_count = position_history_m.shape[1]
    field_count = field_history_v_m.shape[1]
    features = np.zeros((particle_count + field_count, 18), dtype=np.float32)
    features[:particle_count, :7] = (
        (velocities.T - stats.velocity_mean_m_s) / stats.velocity_std_m_s
    ).astype(np.float32)
    features[particle_count:, 7:15] = (
        (field_history_v_m.T - stats.electric_field_mean_v_m)
        / stats.electric_field_std_v_m
    ).astype(np.float32)
    weight_span = stats.weight_max - stats.weight_min
    if weight_span > 0.0:
        features[:particle_count, 15] = (
            (particle_weight - stats.weight_min) / weight_span
        ).astype(np.float32)
    else:
        features[:particle_count, 15] = 1.0
    features[:particle_count, 16] = 1.0
    features[particle_count:, 17] = 1.0
    return features


def rollout(
    model: ModelC,
    trajectory: Trajectory,
    stats: NormalizationStats,
    *,
    device: torch.device,
    radius_m: float = 2532.908790395294,
    maximum_neighbors: int = 128,
) -> Rollout:
    """Predict every state after the eight-snapshot initialization window."""

    model.eval()
    snapshot_count, particle_count = trajectory.wrapped_positions_m.shape
    predicted_positions = np.empty_like(trajectory.unwrapped_positions_m)
    predicted_fields = np.empty_like(trajectory.electric_field_v_m)
    predicted_positions[:8] = trajectory.unwrapped_positions_m[:8]
    predicted_fields[:8] = trajectory.electric_field_v_m[:8]
    use_cuda = device.type == "cuda"
    graph_build_seconds = 0.0
    inference_seconds = 0.0
    integration_seconds = 0.0

    with torch.inference_mode():
        for next_index in range(8, snapshot_count):
            history = slice(next_index - 8, next_index)
            position_history = predicted_positions[history]
            field_history = predicted_fields[history]
            history_times = trajectory.times_s[history]
            current_wrapped = wrap_positions(
                position_history[-1], trajectory.box_length_m
            )

            graph_started = perf_counter()
            all_positions = np.concatenate((current_wrapped, trajectory.x_grid_m))
            graph = periodic_radius_graph(
                all_positions,
                box_length_m=trajectory.box_length_m,
                radius_m=radius_m,
                maximum_neighbors=maximum_neighbors,
            )
            features = _node_features(
                position_history,
                field_history,
                history_times,
                trajectory.particle_weight,
                stats,
            )
            graph_build_seconds += perf_counter() - graph_started

            inference_started = perf_counter()
            node_tensor = torch.from_numpy(features).to(device)
            edge_features = torch.from_numpy(graph.edge_features).to(device)
            edge_index = torch.from_numpy(graph.edge_index).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_cuda,
            ):
                output = model(node_tensor, edge_features, edge_index)
            output = output.float().cpu().numpy()
            inference_seconds += perf_counter() - inference_started

            normalized_acceleration = output[:particle_count, 0]
            normalized_field = output[particle_count:, 1]
            acceleration = (
                normalized_acceleration * stats.acceleration_std_m_s2
                + stats.acceleration_mean_m_s2
            )
            predicted_fields[next_index] = (
                normalized_field * stats.electric_field_std_v_m
                + stats.electric_field_mean_v_m
            )

            integration_started = perf_counter()
            previous_interval = history_times[-1] - history_times[-2]
            previous_velocity = (
                position_history[-1] - position_history[-2]
            ) / previous_interval
            next_interval = trajectory.times_s[next_index] - history_times[-1]
            next_velocity = previous_velocity + acceleration * next_interval
            predicted_positions[next_index] = (
                position_history[-1] + next_velocity * next_interval
            )
            integration_seconds += perf_counter() - integration_started

    return Rollout(
        case_id=trajectory.case_id,
        times_s=trajectory.times_s.copy(),
        unwrapped_positions_m=predicted_positions,
        wrapped_positions_m=wrap_positions(
            predicted_positions, trajectory.box_length_m
        ),
        electric_field_v_m=predicted_fields,
        graph_build_seconds=graph_build_seconds,
        inference_seconds=inference_seconds,
        integration_seconds=integration_seconds,
    )
