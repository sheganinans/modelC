"""Deterministic full-split validation for protocol v2 checkpoint selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.metrics import evaluate_rollout
from modelc.model import ModelC
from modelc.rollout import rollout


def teacher_forced_validation(
    model: ModelC,
    validation_paths: tuple[Path, ...],
    stats: NormalizationStats,
    *,
    device: torch.device,
    end_index: int = 127,
) -> dict[str, float | int | bool]:
    """Evaluate one fixed teacher-forced example from every validation case."""

    model.eval()
    acceleration_losses: list[float] = []
    field_losses: list[float] = []
    persistence_acceleration_losses: list[float] = []
    persistence_field_losses: list[float] = []
    with torch.inference_mode():
        for path in validation_paths:
            trajectory = Trajectory(path)
            example = trajectory.graph_example(end_index, stats)
            nodes = torch.from_numpy(example.node_features).to(device)
            edge_features = torch.from_numpy(example.graph.edge_features).to(device)
            edge_index = torch.from_numpy(example.graph.edge_index).to(device)
            particle_count = len(example.particle_acceleration_target)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                output = model(nodes, edge_features, edge_index)
            output = output.float()
            acceleration_target = torch.from_numpy(
                example.particle_acceleration_target
            ).to(device)
            field_target = torch.from_numpy(example.field_target).to(device)
            acceleration_losses.append(
                float(
                    F.mse_loss(
                        output[:particle_count, 0], acceleration_target
                    ).cpu()
                )
            )
            field_losses.append(
                float(
                    F.mse_loss(output[particle_count:, 1], field_target).cpu()
                )
            )
            persistence_acceleration = torch.full_like(
                acceleration_target,
                -stats.acceleration_mean_m_s2 / stats.acceleration_std_m_s2,
            )
            persistence_acceleration_losses.append(
                float(F.mse_loss(persistence_acceleration, acceleration_target).cpu())
            )
            persistence_field_losses.append(
                float(F.mse_loss(nodes[particle_count:, 14], field_target).cpu())
            )
    acceleration = float(np.median(acceleration_losses))
    field = float(np.median(field_losses))
    acceleration_baseline = float(np.median(persistence_acceleration_losses))
    field_baseline = float(np.median(persistence_field_losses))
    return {
        "case_count": len(validation_paths),
        "end_index": end_index,
        "median_normalized_acceleration_mse": acceleration,
        "median_normalized_field_mse": field,
        "median_persistence_normalized_acceleration_mse": acceleration_baseline,
        "median_persistence_normalized_field_mse": field_baseline,
        "acceleration_mse_to_persistence_ratio": acceleration
        / acceleration_baseline,
        "field_mse_to_persistence_ratio": field / field_baseline,
        "beats_both_persistence_baselines": bool(
            acceleration < acceleration_baseline and field < field_baseline
        ),
    }


def full_validation(
    model: ModelC,
    validation_paths: tuple[Path, ...],
    stats: NormalizationStats,
    *,
    device: torch.device,
) -> dict[str, object]:
    """Roll out every validation case and aggregate the prospective gates."""

    records: list[dict[str, object]] = []
    for path in validation_paths:
        trajectory = Trajectory(path)
        prediction = rollout(model, trajectory, stats, device=device)
        records.append(evaluate_rollout(trajectory, prediction).to_dict())
    unstable = [
        record
        for record in records
        if bool(record["epoch_empirical_unstable"])
        and record["growth_rate_relative_error"] is not None
    ]
    epoch_labels = np.asarray(
        [record["epoch_empirical_unstable"] for record in records], dtype=bool
    )
    stability_accuracy = float(
        np.mean(
            [
                record["epoch_empirical_unstable"]
                == record["predicted_empirical_unstable"]
                for record in records
            ]
        )
    )
    majority_baseline = float(
        max(np.mean(epoch_labels), 1.0 - np.mean(epoch_labels))
    )
    dominant_exact = float(
        np.mean(
            [
                record["epoch_dominant_mode"] == record["predicted_dominant_mode"]
                for record in records
            ]
        )
    )
    dominant_adjacent = float(
        np.mean(
            [
                abs(
                    int(record["epoch_dominant_mode"])
                    - int(record["predicted_dominant_mode"])
                )
                <= 1
                for record in records
            ]
        )
    )
    epoch_energy = float(
        np.median([abs(record["epoch_total_energy_drift"]) for record in records])
    )
    predicted_energy = float(
        np.median(
            [abs(record["predicted_total_energy_drift"]) for record in records]
        )
    )
    position = float(
        np.median([record["periodic_position_mse_km2"] for record in records])
    )
    growth = float(
        np.median([record["growth_rate_relative_error"] for record in unstable])
    )
    all_finite = all(bool(record["finite"]) for record in records)
    energy_ratio = predicted_energy / max(epoch_energy, np.finfo(float).tiny)
    summary = {
        "case_count": len(records),
        "all_finite": all_finite,
        "median_periodic_position_mse_km2": position,
        "median_unstable_growth_relative_error": growth,
        "stability_classification_accuracy": stability_accuracy,
        "stability_majority_class_baseline": majority_baseline,
        "dominant_mode_exact_accuracy": dominant_exact,
        "dominant_mode_adjacent_accuracy": dominant_adjacent,
        "dominant_mode_chance_baseline": 1.0 / 30.0,
        "median_density_spectrum_nrmse": float(
            np.median([record["density_spectrum_nrmse"] for record in records])
        ),
        "median_field_spectrum_nrmse": float(
            np.median([record["field_spectrum_nrmse"] for record in records])
        ),
        "median_absolute_epoch_total_energy_drift": epoch_energy,
        "median_absolute_predicted_total_energy_drift": predicted_energy,
        "energy_drift_magnitude_ratio": energy_ratio,
        "gates": {
            "all_finite": all_finite,
            "position_mse": position <= 9492.67,
            "unstable_growth": growth <= 0.15,
            "stability_above_majority": stability_accuracy > majority_baseline,
            "dominant_mode_above_chance": dominant_exact > 1.0 / 30.0,
            "energy_same_order": energy_ratio <= 10.0,
        },
    }
    summary["all_rollout_gates_pass"] = all(summary["gates"].values())
    return {"summary": summary, "records": records}
