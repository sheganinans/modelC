"""Assess protocol-v2 diagnostic and training development gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_aggregate", type=Path)
    parser.add_argument("ladder_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnostics = json.loads(
        args.diagnostic_aggregate.read_text(encoding="utf-8")
    )
    modes = diagnostics.get("modes", {})
    teacher = modes.get("teacher_forced")
    autoregressive = modes.get("autoregressive")
    teacher_pass = bool(
        teacher
        and teacher["median_acceleration_mse_to_persistence_ratio"] < 1.0
        and teacher["median_field_mse_to_persistence_ratio"] < 1.0
    )
    autoregressive_pass = bool(
        autoregressive
        and autoregressive["all_finite"]
        and autoregressive["median_periodic_position_mse_km2"] <= 9492.67
        and autoregressive["median_unstable_growth_relative_error"] <= 0.15
        and autoregressive["stability_classification_accuracy"]
        > autoregressive["stability_majority_class_baseline"]
        and autoregressive["dominant_mode_exact_accuracy"]
        > autoregressive["dominant_mode_chance_baseline"]
        and autoregressive["energy_drift_magnitude_ratio"] <= 10.0
    )
    if not teacher_pass:
        diagnosis = "teacher-forced one-step failure"
    elif not autoregressive_pass:
        diagnosis = "autoregressive exposure or feedback failure"
    else:
        diagnosis = "v1 checkpoint passes v2 development gates"

    milestones: list[dict[str, object]] = []
    for path in sorted(args.ladder_directory.glob("validation-step-*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        teacher_validation = result["teacher_validation"]
        rollout_summary = result["summary"]
        milestone_teacher_pass = bool(
            teacher_validation["beats_both_persistence_baselines"]
        )
        milestone_rollout_pass = bool(
            rollout_summary["all_rollout_gates_pass"]
        )
        milestones.append(
            {
                "step": result["step"],
                "teacher_forced_gate": milestone_teacher_pass,
                "rollout_gates": rollout_summary["gates"],
                "all_development_gates_pass": (
                    milestone_teacher_pass and milestone_rollout_pass
                ),
                "median_periodic_position_mse_km2": rollout_summary[
                    "median_periodic_position_mse_km2"
                ],
                "median_unstable_growth_relative_error": rollout_summary[
                    "median_unstable_growth_relative_error"
                ],
                "stability_classification_accuracy": rollout_summary[
                    "stability_classification_accuracy"
                ],
                "dominant_mode_exact_accuracy": rollout_summary[
                    "dominant_mode_exact_accuracy"
                ],
                "energy_drift_magnitude_ratio": rollout_summary[
                    "energy_drift_magnitude_ratio"
                ],
                "acceleration_mse_to_persistence_ratio": teacher_validation[
                    "acceleration_mse_to_persistence_ratio"
                ],
                "field_mse_to_persistence_ratio": teacher_validation[
                    "field_mse_to_persistence_ratio"
                ],
            }
        )
    any_pass = any(
        bool(milestone["all_development_gates_pass"])
        for milestone in milestones
    )
    result = {
        "diagnostics_complete": diagnostics.get("complete", False),
        "v1_checkpoint_diagnosis": diagnosis,
        "v1_teacher_forced_gate": teacher_pass,
        "v1_autoregressive_gate": autoregressive_pass,
        "multi_step_training_indicated": teacher_pass and not autoregressive_pass,
        "milestones": milestones,
        "fresh_confirmation_panel_allowed": any_pass,
        "decision": (
            "freeze passing configuration and generate fresh panel"
            if any_pass
            else "do not generate fresh panel"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
