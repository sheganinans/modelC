"""Run protocol-v2 teacher-forced and oracle diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.diagnostics_v2 import (
    DIAGNOSTIC_MODES,
    connectivity_summary,
    diagnostic_rollout,
    field_charge_residuals,
    horizon_errors,
    one_step_errors,
    translation_equivariance_errors,
)
from modelc.metrics import evaluate_rollout
from modelc.model import ModelC


def _safe_json(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    return value


def _median(records: list[dict[str, object]], section: str, key: str) -> float:
    values = [record[section][key] for record in records]
    finite = np.asarray([value for value in values if value is not None], dtype=float)
    return float(np.median(finite))


def _aggregate_mode(records: list[dict[str, object]]) -> dict[str, object]:
    epoch_unstable = [
        record
        for record in records
        if bool(record["rollout"]["epoch_empirical_unstable"])
        and record["rollout"]["growth_rate_relative_error"] is not None
    ]
    epoch_labels = np.asarray(
        [record["rollout"]["epoch_empirical_unstable"] for record in records],
        dtype=bool,
    )
    stability_correct = [
        record["rollout"]["epoch_empirical_unstable"]
        == record["rollout"]["predicted_empirical_unstable"]
        for record in records
    ]
    exact_mode = [
        record["rollout"]["epoch_dominant_mode"]
        == record["rollout"]["predicted_dominant_mode"]
        for record in records
    ]
    adjacent_mode = [
        abs(
            int(record["rollout"]["epoch_dominant_mode"])
            - int(record["rollout"]["predicted_dominant_mode"])
        )
        <= 1
        for record in records
    ]
    epoch_energy = np.asarray(
        [abs(record["rollout"]["epoch_total_energy_drift"]) for record in records],
        dtype=float,
    )
    predicted_energy = np.asarray(
        [abs(record["rollout"]["predicted_total_energy_drift"]) for record in records],
        dtype=float,
    )
    result = {
        "case_count": len(records),
        "all_finite": all(bool(record["rollout"]["finite"]) for record in records),
        "median_periodic_position_mse_km2": _median(
            records, "rollout", "periodic_position_mse_km2"
        ),
        "median_unstable_growth_relative_error": float(
            np.median(
                [
                    record["rollout"]["growth_rate_relative_error"]
                    for record in epoch_unstable
                ]
            )
        ),
        "stability_classification_accuracy": float(np.mean(stability_correct)),
        "stability_majority_class_baseline": float(
            max(np.mean(epoch_labels), 1.0 - np.mean(epoch_labels))
        ),
        "dominant_mode_exact_accuracy": float(np.mean(exact_mode)),
        "dominant_mode_adjacent_accuracy": float(np.mean(adjacent_mode)),
        "dominant_mode_chance_baseline": 1.0 / 30.0,
        "median_normalized_acceleration_mse": _median(
            records, "one_step", "normalized_acceleration_mse"
        ),
        "median_normalized_field_mse": _median(
            records, "one_step", "normalized_field_mse"
        ),
        "median_acceleration_mse_to_persistence_ratio": _median(
            records, "one_step", "acceleration_mse_to_persistence_ratio"
        ),
        "median_field_mse_to_persistence_ratio": _median(
            records, "one_step", "field_mse_to_persistence_ratio"
        ),
        "median_gauss_law_relative_residual": _median(
            records, "physics", "median_gauss_law_relative_residual"
        ),
        "median_charge_neutrality_relative_error": _median(
            records, "physics", "median_charge_neutrality_relative_error"
        ),
        "epoch_median_gauss_law_relative_residual": _median(
            records, "physics", "epoch_median_gauss_law_relative_residual"
        ),
        "median_absolute_epoch_total_energy_drift": float(
            np.median(epoch_energy)
        ),
        "median_absolute_predicted_total_energy_drift": float(
            np.median(predicted_energy)
        ),
        "energy_drift_magnitude_ratio": float(
            np.median(predicted_energy)
            / max(np.median(epoch_energy), np.finfo(float).tiny)
        ),
        "particle_zero_nonself_fraction": _median(
            records, "connectivity", "particle_zero_nonself_fraction"
        ),
        "field_zero_nonself_fraction": _median(
            records, "connectivity", "field_zero_nonself_fraction"
        ),
        "particle_neighbor_cap_fraction": _median(
            records, "connectivity", "particle_neighbor_cap_fraction"
        ),
        "field_neighbor_cap_fraction": _median(
            records, "connectivity", "field_neighbor_cap_fraction"
        ),
    }
    result["horizons"] = [
        {
            "time_s": float(
                np.median([record["horizons"][index]["time_s"] for record in records])
            ),
            **{
                key: float(
                    np.median(
                        [record["horizons"][index][key] for record in records]
                    )
                )
                for key in (
                    "periodic_position_mse_km2",
                    "velocity_rmse_m_s",
                    "electric_field_nrmse",
                    "density_nrmse",
                )
            },
        }
        for index in range(len(records[0]["horizons"]))
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument(
        "--modes", nargs="+", choices=DIAGNOSTIC_MODES, default=DIAGNOSTIC_MODES
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-save-rollouts", action="store_true")
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be non-negative and limit must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("protocol-v2 diagnostics require CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stats = NormalizationStats(**checkpoint["normalization"])
    model = ModelC(checkpoint_processor=False).to(device)
    model.load_state_dict(checkpoint["model"])
    all_paths = tuple(sorted((args.dataset_root / args.split).glob("*.npz")))
    stop = None if args.limit is None else args.offset + args.limit
    paths = all_paths[args.offset:stop]
    if not paths:
        parser.error("the requested trajectory slice is empty")
    args.output_directory.mkdir(parents=True, exist_ok=True)

    for path in paths:
        trajectory = Trajectory(path)
        equivariance_path = args.output_directory / f"{trajectory.case_id}-equivariance.json"
        if not equivariance_path.exists():
            equivariance = translation_equivariance_errors(
                model, trajectory, stats, device=device
            )
            equivariance_path.write_text(
                json.dumps(_safe_json(equivariance), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        for mode in args.modes:
            mode_directory = args.output_directory / mode
            mode_directory.mkdir(parents=True, exist_ok=True)
            metrics_path = mode_directory / f"{trajectory.case_id}-metrics.json"
            rollout_path = mode_directory / f"{trajectory.case_id}-rollout.npz"
            if metrics_path.exists() and (
                args.no_save_rollouts or rollout_path.exists()
            ):
                print(f"{mode}/{trajectory.case_id}: already diagnosed", flush=True)
                continue
            prediction = diagnostic_rollout(
                model, trajectory, stats, mode=mode, device=device
            )
            metrics = {
                "case_id": trajectory.case_id,
                "mode": mode,
                "one_step": one_step_errors(prediction, trajectory, stats),
                "rollout": evaluate_rollout(
                    trajectory, prediction.rollout
                ).to_dict(),
                "physics": field_charge_residuals(
                    trajectory, prediction.rollout
                ),
                "connectivity": connectivity_summary(prediction),
                "horizons": horizon_errors(trajectory, prediction.rollout),
            }
            metrics_path.write_text(
                json.dumps(_safe_json(metrics), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if not args.no_save_rollouts:
                np.savez_compressed(
                    rollout_path,
                    times_s=prediction.rollout.times_s,
                    wrapped_positions_m=prediction.rollout.wrapped_positions_m,
                    unwrapped_positions_m=prediction.rollout.unwrapped_positions_m,
                    electric_field_v_m=prediction.rollout.electric_field_v_m,
                )
            print(
                json.dumps(
                    {
                        "case_id": trajectory.case_id,
                        "mode": mode,
                        "position_mse_km2": metrics["rollout"][
                            "periodic_position_mse_km2"
                        ],
                        "growth_relative_error": metrics["rollout"][
                            "growth_rate_relative_error"
                        ],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    aggregate: dict[str, object] = {
        "expected_case_count": len(all_paths),
        "split": args.split,
        "modes": {},
    }
    for mode in args.modes:
        metric_paths = sorted((args.output_directory / mode).glob("*-metrics.json"))
        records = [
            json.loads(path.read_text(encoding="utf-8")) for path in metric_paths
        ]
        if records:
            aggregate["modes"][mode] = _aggregate_mode(records)
    equivariance_records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.output_directory.glob("*-equivariance.json"))
    ]
    if equivariance_records:
        aggregate["equivariance"] = {
            key: float(np.median([record[key] for record in equivariance_records]))
            for key in equivariance_records[0]
        }
    aggregate["complete"] = all(
        mode in aggregate["modes"]
        and aggregate["modes"][mode]["case_count"] == len(all_paths)
        for mode in args.modes
    )
    (args.output_directory / "aggregate.json").write_text(
        json.dumps(_safe_json(aggregate), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_safe_json(aggregate), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
