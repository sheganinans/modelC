from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from modelc.metrics import deposit_density
from modelc.phase2_figures_cli import (
    CachedRollout,
    compare_rollout_records,
    compute_horizon_errors,
    select_representative_cases,
)


def _record(
    case_id: str,
    *,
    unstable: bool,
    position: float,
    growth: float,
    energy: float,
    epoch_mode: int = 3,
    predicted_mode: int = 3,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "epoch_empirical_unstable": unstable,
        "periodic_position_mse_km2": position,
        "growth_rate_relative_error": growth,
        "predicted_total_energy_drift": energy,
        "predicted_empirical_unstable": unstable,
        "epoch_dominant_mode": epoch_mode,
        "predicted_dominant_mode": predicted_mode,
    }


def test_representative_selection_applies_all_scalar_roles() -> None:
    records = [
        _record("stable-low", unstable=False, position=1.0, growth=0.3, energy=0.01),
        _record("stable-mid", unstable=False, position=3.0, growth=0.2, energy=-0.8),
        _record("stable-high", unstable=False, position=5.0, growth=0.4, energy=0.02),
        _record("unstable-low", unstable=True, position=10.0, growth=0.1, energy=0.03),
        _record(
            "unstable-mid",
            unstable=True,
            position=20.0,
            growth=0.2,
            energy=0.04,
            predicted_mode=4,
        ),
        _record(
            "unstable-high",
            unstable=True,
            position=30.0,
            growth=0.3,
            energy=0.05,
            predicted_mode=5,
        ),
    ]

    selection = {
        item["role"]: item for item in select_representative_cases(records)
    }

    assert selection["median_position_stable"]["case_id"] == "stable-mid"
    assert selection["median_position_unstable"]["case_id"] == "unstable-mid"
    assert selection["median_unstable_growth_error"]["case_id"] == "unstable-mid"
    assert selection["largest_position_error"]["case_id"] == "unstable-high"
    assert (
        selection["largest_predicted_energy_drift_magnitude"]["case_id"]
        == "stable-mid"
    )
    assert selection["smallest_position_mode_miss"]["case_id"] == "unstable-mid"
    assert selection["largest_position_mode_miss"]["case_id"] == "unstable-high"

def test_rollout_comparison_keeps_frozen_and_cached_metrics_distinct() -> None:
    frozen = [
        _record("a", unstable=False, position=1.0, growth=0.1, energy=-0.2),
        _record("b", unstable=True, position=3.0, growth=0.3, energy=0.4),
    ]
    cached = [dict(record) for record in frozen]
    cached[0]["periodic_position_mse_km2"] = 2.0
    cached[0]["predicted_empirical_unstable"] = True
    cached[1]["predicted_dominant_mode"] = 4

    comparison = compare_rollout_records(frozen, cached)

    assert comparison["predicted_stability_agreement_fraction"] == 0.5
    assert comparison["predicted_dominant_mode_agreement_fraction"] == 0.5
    position = comparison["metrics"]["periodic_position_mse_km2"]
    assert position["frozen_median"] == 2.0
    assert position["cached_median"] == 2.5


def test_horizon_errors_are_zero_for_exact_rollout() -> None:
    times = np.arange(10, dtype=np.float64)
    positions = np.stack(
        [np.asarray([0.25 + 0.1 * index, 5.25 - 0.1 * index]) for index in range(10)]
    )
    wrapped = np.mod(positions, 10.0)
    weights = np.ones(2, dtype=np.float64)
    density = deposit_density(wrapped, weights, 10.0, bins=4)
    field = np.stack(
        [np.asarray([index, -index, 0.5 * index, -0.5 * index]) for index in range(10)]
    )
    trajectory = SimpleNamespace(
        times_s=times,
        unwrapped_positions_m=positions,
        wrapped_positions_m=wrapped,
        particle_weight=weights,
        box_length_m=10.0,
        x_grid_m=np.arange(4),
        electron_density_m_inv=density,
        electric_field_v_m=field,
    )
    prediction = CachedRollout(
        times_s=times.copy(),
        wrapped_positions_m=wrapped.copy(),
        unwrapped_positions_m=positions.copy(),
        electric_field_v_m=field.copy(),
    )

    errors = compute_horizon_errors(trajectory, prediction)

    np.testing.assert_array_equal(errors.horizon_ms, [0.0, 1000.0, 2000.0])
    np.testing.assert_array_equal(errors.position_mse_km2, 0.0)
    np.testing.assert_array_equal(errors.field_nrmse, 0.0)
    np.testing.assert_array_equal(errors.density_nrmse, 0.0)
    np.testing.assert_array_equal(errors.velocity_wasserstein_km_s, 0.0)
