"""Teacher-forced and hybrid-oracle rollouts for protocol v2 diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.constants import elementary_charge, epsilon_0

from modelc.dataset.graph import periodic_radius_graph
from modelc.dataset.periodic import wrap_positions
from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.metrics import deposit_density
from modelc.model import ModelC
from modelc.rollout import Rollout, _node_features

DiagnosticMode = Literal[
    "teacher_forced",
    "autoregressive",
    "true_field",
    "true_particles",
]
DIAGNOSTIC_MODES: tuple[DiagnosticMode, ...] = (
    "teacher_forced",
    "autoregressive",
    "true_field",
    "true_particles",
)


@dataclass(frozen=True, slots=True)
class DiagnosticRollout:
    """Rollout plus raw model outputs and graph-connectivity observations."""

    rollout: Rollout
    normalized_acceleration: np.ndarray
    normalized_field: np.ndarray
    particle_nonself_degrees: np.ndarray
    field_nonself_degrees: np.ndarray


def diagnostic_rollout(
    model: ModelC,
    trajectory: Trajectory,
    stats: NormalizationStats,
    *,
    mode: DiagnosticMode,
    device: torch.device,
    radius_m: float = 2532.908790395294,
    maximum_neighbors: int = 128,
) -> DiagnosticRollout:
    """Run one diagnostic mode while retaining every one-step model output."""

    if mode not in DIAGNOSTIC_MODES:
        raise ValueError(f"unsupported diagnostic mode: {mode}")
    model.eval()
    snapshot_count, particle_count = trajectory.wrapped_positions_m.shape
    field_count = trajectory.electric_field_v_m.shape[1]
    predicted_positions = np.empty_like(trajectory.unwrapped_positions_m)
    predicted_fields = np.empty_like(trajectory.electric_field_v_m)
    normalized_acceleration = np.full(
        (snapshot_count, particle_count), np.nan, dtype=np.float32
    )
    normalized_field = np.full(
        (snapshot_count, field_count), np.nan, dtype=np.float32
    )
    predicted_positions[:8] = trajectory.unwrapped_positions_m[:8]
    predicted_fields[:8] = trajectory.electric_field_v_m[:8]
    particle_degrees: list[np.ndarray] = []
    field_degrees: list[np.ndarray] = []
    use_cuda = device.type == "cuda"

    with torch.inference_mode():
        for next_index in range(8, snapshot_count):
            history = slice(next_index - 8, next_index)
            if mode in ("teacher_forced", "true_particles"):
                position_history = trajectory.unwrapped_positions_m[history]
            else:
                position_history = predicted_positions[history]
            if mode in ("teacher_forced", "true_field"):
                field_history = trajectory.electric_field_v_m[history]
            else:
                field_history = predicted_fields[history]
            history_times = trajectory.times_s[history]
            current_wrapped = wrap_positions(
                position_history[-1], trajectory.box_length_m
            )
            graph = periodic_radius_graph(
                np.concatenate((current_wrapped, trajectory.x_grid_m)),
                box_length_m=trajectory.box_length_m,
                radius_m=radius_m,
                maximum_neighbors=maximum_neighbors,
            )
            receiver_degree = np.bincount(
                graph.edge_index[1], minlength=particle_count + field_count
            ) - 1
            particle_degrees.append(receiver_degree[:particle_count])
            field_degrees.append(receiver_degree[particle_count:])
            features = _node_features(
                position_history,
                field_history,
                history_times,
                trajectory.particle_weight,
                stats,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_cuda,
            ):
                output_tensor = model(
                    torch.from_numpy(features).to(device),
                    torch.from_numpy(graph.edge_features).to(device),
                    torch.from_numpy(graph.edge_index).to(device),
                )
            output = output_tensor.float().cpu().numpy()
            normalized_acceleration[next_index] = output[:particle_count, 0]
            normalized_field[next_index] = output[particle_count:, 1]
            acceleration = (
                normalized_acceleration[next_index] * stats.acceleration_std_m_s2
                + stats.acceleration_mean_m_s2
            )
            predicted_fields[next_index] = (
                normalized_field[next_index] * stats.electric_field_std_v_m
                + stats.electric_field_mean_v_m
            )
            previous_interval = history_times[-1] - history_times[-2]
            previous_velocity = (
                position_history[-1] - position_history[-2]
            ) / previous_interval
            next_interval = trajectory.times_s[next_index] - history_times[-1]
            next_velocity = previous_velocity + acceleration * next_interval
            predicted_positions[next_index] = (
                position_history[-1] + next_velocity * next_interval
            )

    result = Rollout(
        case_id=trajectory.case_id,
        times_s=trajectory.times_s.copy(),
        unwrapped_positions_m=predicted_positions,
        wrapped_positions_m=wrap_positions(
            predicted_positions, trajectory.box_length_m
        ),
        electric_field_v_m=predicted_fields,
        graph_build_seconds=0.0,
        inference_seconds=0.0,
        integration_seconds=0.0,
    )
    return DiagnosticRollout(
        rollout=result,
        normalized_acceleration=normalized_acceleration,
        normalized_field=normalized_field,
        particle_nonself_degrees=np.concatenate(particle_degrees),
        field_nonself_degrees=np.concatenate(field_degrees),
    )


def one_step_errors(
    prediction: DiagnosticRollout,
    trajectory: Trajectory,
    stats: NormalizationStats,
) -> dict[str, float]:
    """Compare model outputs with targets and physical persistence baselines."""

    predicted_acceleration = prediction.normalized_acceleration[8:]
    true_acceleration_physical = trajectory.accelerations_m_s2[6:]
    true_acceleration = (
        true_acceleration_physical - stats.acceleration_mean_m_s2
    ) / stats.acceleration_std_m_s2
    predicted_field = prediction.normalized_field[8:]
    true_field = (
        trajectory.electric_field_v_m[8:] - stats.electric_field_mean_v_m
    ) / stats.electric_field_std_v_m
    persistence_acceleration = np.full_like(
        true_acceleration,
        -stats.acceleration_mean_m_s2 / stats.acceleration_std_m_s2,
    )
    persistence_field = (
        trajectory.electric_field_v_m[7:-1] - stats.electric_field_mean_v_m
    ) / stats.electric_field_std_v_m
    acceleration_mse = float(np.mean((predicted_acceleration - true_acceleration) ** 2))
    field_mse = float(np.mean((predicted_field - true_field) ** 2))
    acceleration_baseline = float(
        np.mean((persistence_acceleration - true_acceleration) ** 2)
    )
    field_baseline = float(np.mean((persistence_field - true_field) ** 2))
    predicted_acceleration_physical = (
        predicted_acceleration * stats.acceleration_std_m_s2
        + stats.acceleration_mean_m_s2
    )
    predicted_field_physical = (
        predicted_field * stats.electric_field_std_v_m
        + stats.electric_field_mean_v_m
    )
    return {
        "normalized_acceleration_mse": acceleration_mse,
        "normalized_field_mse": field_mse,
        "persistence_normalized_acceleration_mse": acceleration_baseline,
        "persistence_normalized_field_mse": field_baseline,
        "acceleration_mse_to_persistence_ratio": acceleration_mse
        / acceleration_baseline,
        "field_mse_to_persistence_ratio": field_mse / field_baseline,
        "acceleration_rmse_m_s2": float(
            np.sqrt(
                np.mean(
                    (predicted_acceleration_physical - true_acceleration_physical)
                    ** 2
                )
            )
        ),
        "electric_field_rmse_v_m": float(
            np.sqrt(
                np.mean(
                    (
                        predicted_field_physical
                        - trajectory.electric_field_v_m[8:]
                    )
                    ** 2
                )
            )
        ),
    }


def horizon_errors(
    trajectory: Trajectory,
    rollout_result: Rollout,
    *,
    requested_times_s: tuple[float, ...] = (0.015, 0.030, 0.060, 0.120, 0.150),
) -> list[dict[str, float]]:
    """Measure position, velocity, field, and density errors at fixed horizons."""

    predicted_density = deposit_density(
        rollout_result.wrapped_positions_m,
        trajectory.particle_weight,
        trajectory.box_length_m,
        bins=trajectory.x_grid_m.size,
    )
    truth_velocity = np.diff(trajectory.unwrapped_positions_m, axis=0) / np.diff(
        trajectory.times_s
    )[:, None]
    predicted_velocity = np.diff(rollout_result.unwrapped_positions_m, axis=0) / np.diff(
        trajectory.times_s
    )[:, None]
    field_scale = max(
        float(np.std(trajectory.electric_field_v_m[8:])),
        np.finfo(float).tiny,
    )
    density_scale = max(
        float(np.std(trajectory.electron_density_m_inv[8:])),
        np.finfo(float).tiny,
    )
    records: list[dict[str, float]] = []
    for requested_time in requested_times_s:
        index = int(np.argmin(np.abs(trajectory.times_s - requested_time)))
        index = max(index, 8)
        displacement = (
            rollout_result.wrapped_positions_m[index]
            - trajectory.wrapped_positions_m[index]
        )
        displacement -= trajectory.box_length_m * np.round(
            displacement / trajectory.box_length_m
        )
        records.append(
            {
                "time_s": float(trajectory.times_s[index]),
                "periodic_position_mse_km2": float(
                    np.mean((displacement / 1000.0) ** 2)
                ),
                "velocity_rmse_m_s": float(
                    np.sqrt(
                        np.mean(
                            (
                                predicted_velocity[index - 1]
                                - truth_velocity[index - 1]
                            )
                            ** 2
                        )
                    )
                ),
                "electric_field_nrmse": float(
                    np.sqrt(
                        np.mean(
                            (
                                rollout_result.electric_field_v_m[index]
                                - trajectory.electric_field_v_m[index]
                            )
                            ** 2
                        )
                    )
                    / field_scale
                ),
                "density_nrmse": float(
                    np.sqrt(
                        np.mean(
                            (
                                predicted_density[index]
                                - trajectory.electron_density_m_inv[index]
                            )
                            ** 2
                        )
                    )
                    / density_scale
                ),
            }
        )
    return records


def gauss_law_relative_residual(
    electric_field_v_m: np.ndarray,
    electron_density_m_inv: np.ndarray,
    *,
    ion_density_m_inv: float,
    box_length_m: float,
) -> np.ndarray:
    """Evaluate spectral one-dimensional Gauss-law residual by snapshot."""

    if electric_field_v_m.shape != electron_density_m_inv.shape:
        raise ValueError("field and density shapes must match")
    if electric_field_v_m.ndim != 2:
        raise ValueError("field and density must be two-dimensional")
    charge_density = elementary_charge * (
        ion_density_m_inv - electron_density_m_inv
    )
    charge_density -= charge_density.mean(axis=1, keepdims=True)
    cell_width = box_length_m / electric_field_v_m.shape[1]
    wavenumber = 2.0 * np.pi * np.fft.rfftfreq(
        electric_field_v_m.shape[1], d=cell_width
    )
    field_modes = np.fft.rfft(electric_field_v_m, axis=1)
    divergence = np.fft.irfft(
        1j * wavenumber[None, :] * field_modes,
        n=electric_field_v_m.shape[1],
        axis=1,
    )
    source = charge_density / epsilon_0
    residual_rms = np.sqrt(np.mean((divergence - source) ** 2, axis=1))
    source_rms = np.sqrt(np.mean(source**2, axis=1))
    return residual_rms / np.maximum(source_rms, np.finfo(float).tiny)


def charge_neutrality_relative_error(
    electron_density_m_inv: np.ndarray,
    ion_density_m_inv: float,
) -> np.ndarray:
    """Return the relative spatial mean charge imbalance by snapshot."""

    return (
        np.abs(np.mean(electron_density_m_inv, axis=1) - ion_density_m_inv)
        / ion_density_m_inv
    )


def field_charge_residuals(
    trajectory: Trajectory,
    rollout_result: Rollout,
) -> dict[str, float]:
    """Compare predicted and EPOCH neutral-charge and Gauss-law residuals."""

    predicted_density = deposit_density(
        rollout_result.wrapped_positions_m[8:],
        trajectory.particle_weight,
        trajectory.box_length_m,
        bins=trajectory.x_grid_m.size,
    )
    truth_density = trajectory.electron_density_m_inv[8:]
    ion_density = 2.0 * trajectory.beam_density_m_inv
    predicted_neutrality = charge_neutrality_relative_error(
        predicted_density, ion_density
    )
    epoch_neutrality = charge_neutrality_relative_error(
        truth_density, ion_density
    )
    predicted_gauss = gauss_law_relative_residual(
        rollout_result.electric_field_v_m[8:],
        predicted_density,
        ion_density_m_inv=ion_density,
        box_length_m=trajectory.box_length_m,
    )
    epoch_gauss = gauss_law_relative_residual(
        trajectory.electric_field_v_m[8:],
        truth_density,
        ion_density_m_inv=ion_density,
        box_length_m=trajectory.box_length_m,
    )
    return {
        "median_charge_neutrality_relative_error": float(
            np.median(predicted_neutrality)
        ),
        "maximum_charge_neutrality_relative_error": float(
            np.max(predicted_neutrality)
        ),
        "epoch_median_charge_neutrality_relative_error": float(
            np.median(epoch_neutrality)
        ),
        "median_gauss_law_relative_residual": float(np.median(predicted_gauss)),
        "maximum_gauss_law_relative_residual": float(np.max(predicted_gauss)),
        "epoch_median_gauss_law_relative_residual": float(
            np.median(epoch_gauss)
        ),
    }


def connectivity_summary(
    prediction: DiagnosticRollout,
    maximum_neighbors: int = 128,
) -> dict[str, float]:
    """Summarize non-self receiver degrees for particle and field nodes."""

    result: dict[str, float] = {}
    for label, values in (
        ("particle", prediction.particle_nonself_degrees),
        ("field", prediction.field_nonself_degrees),
    ):
        result[f"{label}_nonself_degree_minimum"] = float(np.min(values))
        result[f"{label}_nonself_degree_median"] = float(np.median(values))
        result[f"{label}_nonself_degree_p95"] = float(np.quantile(values, 0.95))
        result[f"{label}_zero_nonself_fraction"] = float(np.mean(values == 0))
        result[f"{label}_neighbor_cap_fraction"] = float(
            np.mean(values == maximum_neighbors - 1)
        )
    return result


def translation_equivariance_errors(
    model: ModelC,
    trajectory: Trajectory,
    stats: NormalizationStats,
    *,
    device: torch.device,
    end_index: int = 7,
    radius_m: float = 2532.908790395294,
    maximum_neighbors: int = 128,
) -> dict[str, float]:
    """Shift a ground-truth state by one grid cell and compare shifted output."""

    history = slice(end_index - 7, end_index + 1)
    position_history = trajectory.unwrapped_positions_m[history]
    field_history = trajectory.electric_field_v_m[history]
    history_times = trajectory.times_s[history]
    cell_width = trajectory.box_length_m / trajectory.x_grid_m.size

    def infer(positions: np.ndarray, fields: np.ndarray) -> np.ndarray:
        wrapped = wrap_positions(positions[-1], trajectory.box_length_m)
        graph = periodic_radius_graph(
            np.concatenate((wrapped, trajectory.x_grid_m)),
            box_length_m=trajectory.box_length_m,
            radius_m=radius_m,
            maximum_neighbors=maximum_neighbors,
        )
        features = _node_features(
            positions,
            fields,
            history_times,
            trajectory.particle_weight,
            stats,
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            value = model(
                torch.from_numpy(features).to(device),
                torch.from_numpy(graph.edge_features).to(device),
                torch.from_numpy(graph.edge_index).to(device),
            )
        return value.float().cpu().numpy()

    model.eval()
    reference = infer(position_history, field_history)
    shifted = infer(
        position_history + cell_width,
        np.roll(field_history, shift=1, axis=1),
    )
    particle_count = trajectory.wrapped_positions_m.shape[1]
    particle_difference = shifted[:particle_count, 0] - reference[:particle_count, 0]
    field_difference = shifted[particle_count:, 1] - np.roll(
        reference[particle_count:, 1], shift=1
    )
    return {
        "translation_particle_normalized_rmse": float(
            np.sqrt(np.mean(particle_difference**2))
        ),
        "translation_particle_normalized_max_abs": float(
            np.max(np.abs(particle_difference))
        ),
        "translation_field_normalized_rmse": float(
            np.sqrt(np.mean(field_difference**2))
        ),
        "translation_field_normalized_max_abs": float(
            np.max(np.abs(field_difference))
        ),
    }
