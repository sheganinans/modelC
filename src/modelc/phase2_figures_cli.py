"""Generate cached-rollout Model C v2.1 validation figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.constants import electron_mass, epsilon_0
from scipy.stats import wasserstein_distance

matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from modelc.dataset.periodic import minimum_image_displacement
from modelc.dataset.schema import Trajectory
from modelc.metrics import deposit_density
from modelc.pic.diagnostics import fit_growth_interval, fourier_amplitudes

EPOCH_COLOR = "#252525"
MODEL_COLOR = "#2563eb"
ERROR_COLOR = "#c026d3"
SECONDARY_COLOR = "#059669"
FIELD_CMAP = "RdBu_r"
DENSITY_CMAP = "viridis"
RESIDUAL_CMAP = "PuOr_r"
INITIALIZATION_SNAPSHOTS = 8


@dataclass(frozen=True, slots=True)
class CachedRollout:
    times_s: np.ndarray
    wrapped_positions_m: np.ndarray
    unwrapped_positions_m: np.ndarray
    electric_field_v_m: np.ndarray


@dataclass(frozen=True, slots=True)
class HorizonErrors:
    horizon_ms: np.ndarray
    position_mse_km2: np.ndarray
    field_nrmse: np.ndarray
    density_nrmse: np.ndarray
    velocity_wasserstein_km_s: np.ndarray


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": "#4b5563",
            "axes.grid": False,
            "axes.labelcolor": "#111827",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "font.size": 9,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
        }
    )


def load_validation_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = list(payload["records"])
    if not records:
        raise ValueError(f"validation record set is empty: {path}")
    case_ids = [str(record["case_id"]) for record in records]
    if case_ids != sorted(case_ids) or len(case_ids) != len(set(case_ids)):
        raise ValueError("validation records must have sorted, unique case identifiers")
    return records

def load_cached_metric_records(
    cache_directory: Path, case_ids: list[str]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case_id in case_ids:
        path = cache_directory / f"{case_id}-metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"missing cached rollout metrics: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if str(record["case_id"]) != case_id:
            raise ValueError(f"{path}: case identifier does not match filename")
        records.append(record)
    return records


def compare_rollout_records(
    frozen_records: list[dict[str, Any]],
    cached_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Quantify numerical reproduction differences without changing selection."""

    frozen_by_id = {
        str(record["case_id"]): record for record in frozen_records
    }
    cached_by_id = {
        str(record["case_id"]): record for record in cached_records
    }
    if frozen_by_id.keys() != cached_by_id.keys():
        raise ValueError("frozen and cached records contain different cases")
    case_ids = sorted(frozen_by_id)
    numeric_metrics = (
        "periodic_position_mse_km2",
        "growth_rate_relative_error",
        "predicted_total_energy_drift",
    )
    comparisons: dict[str, Any] = {}
    for metric in numeric_metrics:
        frozen = np.asarray(
            [frozen_by_id[case_id][metric] for case_id in case_ids],
            dtype=np.float64,
        )
        cached = np.asarray(
            [cached_by_id[case_id][metric] for case_id in case_ids],
            dtype=np.float64,
        )
        comparisons[metric] = {
            "frozen_median": float(np.median(frozen)),
            "cached_median": float(np.median(cached)),
            "median_absolute_case_difference": float(
                np.median(np.abs(cached - frozen))
            ),
            "maximum_absolute_case_difference": float(
                np.max(np.abs(cached - frozen))
            ),
        }
    return {
        "case_count": len(case_ids),
        "selection_source": "frozen step-050000 validation records",
        "figure_rollout_source": "fresh cached CUDA inference",
        "predicted_stability_agreement_fraction": float(
            np.mean(
                [
                    bool(frozen_by_id[case_id]["predicted_empirical_unstable"])
                    == bool(cached_by_id[case_id]["predicted_empirical_unstable"])
                    for case_id in case_ids
                ]
            )
        ),
        "predicted_dominant_mode_agreement_fraction": float(
            np.mean(
                [
                    int(frozen_by_id[case_id]["predicted_dominant_mode"])
                    == int(cached_by_id[case_id]["predicted_dominant_mode"])
                    for case_id in case_ids
                ]
            )
        ),
        "metrics": comparisons,
    }



def _nearest_to_median(
    records: list[dict[str, Any]], metric: str
) -> tuple[dict[str, Any], float]:
    target = float(np.median([float(record[metric]) for record in records]))
    selected = min(
        records,
        key=lambda record: (
            abs(float(record[metric]) - target),
            str(record["case_id"]),
        ),
    )
    return selected, target


def select_representative_cases(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply the frozen scalar-only selection policy from the visualization plan."""

    stable = [record for record in records if not record["epoch_empirical_unstable"]]
    unstable = [record for record in records if record["epoch_empirical_unstable"]]
    misses = [
        record
        for record in records
        if int(record["epoch_dominant_mode"])
        != int(record["predicted_dominant_mode"])
    ]
    if not stable or not unstable or not misses:
        raise ValueError("selection requires stable, unstable, and dominant-mode-miss cases")

    median_unstable, unstable_position_target = _nearest_to_median(
        unstable, "periodic_position_mse_km2"
    )
    median_stable, stable_position_target = _nearest_to_median(
        stable, "periodic_position_mse_km2"
    )
    median_growth, growth_target = _nearest_to_median(
        unstable, "growth_rate_relative_error"
    )
    largest_position = max(
        records,
        key=lambda record: (
            float(record["periodic_position_mse_km2"]),
            str(record["case_id"]),
        ),
    )
    largest_energy = max(
        records,
        key=lambda record: (
            abs(float(record["predicted_total_energy_drift"])),
            str(record["case_id"]),
        ),
    )
    smallest_miss = min(
        misses,
        key=lambda record: (
            float(record["periodic_position_mse_km2"]),
            str(record["case_id"]),
        ),
    )
    largest_miss = max(
        misses,
        key=lambda record: (
            float(record["periodic_position_mse_km2"]),
            str(record["case_id"]),
        ),
    )
    return [
        {
            "role": "median_position_unstable",
            "case_id": median_unstable["case_id"],
            "metric": "periodic_position_mse_km2",
            "value": float(median_unstable["periodic_position_mse_km2"]),
            "target_median": unstable_position_target,
        },
        {
            "role": "median_position_stable",
            "case_id": median_stable["case_id"],
            "metric": "periodic_position_mse_km2",
            "value": float(median_stable["periodic_position_mse_km2"]),
            "target_median": stable_position_target,
        },
        {
            "role": "median_unstable_growth_error",
            "case_id": median_growth["case_id"],
            "metric": "growth_rate_relative_error",
            "value": float(median_growth["growth_rate_relative_error"]),
            "target_median": growth_target,
        },
        {
            "role": "largest_position_error",
            "case_id": largest_position["case_id"],
            "metric": "periodic_position_mse_km2",
            "value": float(largest_position["periodic_position_mse_km2"]),
        },
        {
            "role": "largest_predicted_energy_drift_magnitude",
            "case_id": largest_energy["case_id"],
            "metric": "absolute_predicted_total_energy_drift",
            "value": abs(float(largest_energy["predicted_total_energy_drift"])),
        },
        {
            "role": "smallest_position_mode_miss",
            "case_id": smallest_miss["case_id"],
            "metric": "periodic_position_mse_km2",
            "value": float(smallest_miss["periodic_position_mse_km2"]),
        },
        {
            "role": "largest_position_mode_miss",
            "case_id": largest_miss["case_id"],
            "metric": "periodic_position_mse_km2",
            "value": float(largest_miss["periodic_position_mse_km2"]),
        },
    ]


def load_cached_rollout(path: Path, trajectory: Trajectory) -> CachedRollout:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "times_s",
            "wrapped_positions_m",
            "unwrapped_positions_m",
            "electric_field_v_m",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        result = CachedRollout(
            times_s=archive["times_s"],
            wrapped_positions_m=archive["wrapped_positions_m"],
            unwrapped_positions_m=archive["unwrapped_positions_m"],
            electric_field_v_m=archive["electric_field_v_m"],
        )
    expected_particle_shape = trajectory.wrapped_positions_m.shape
    expected_field_shape = trajectory.electric_field_v_m.shape
    if result.wrapped_positions_m.shape != expected_particle_shape:
        raise ValueError(f"{path}: unexpected wrapped-position shape")
    if result.unwrapped_positions_m.shape != expected_particle_shape:
        raise ValueError(f"{path}: unexpected unwrapped-position shape")
    if result.electric_field_v_m.shape != expected_field_shape:
        raise ValueError(f"{path}: unexpected electric-field shape")
    if not np.array_equal(result.times_s, trajectory.times_s):
        raise ValueError(f"{path}: rollout times do not match source trajectory")
    arrays = (
        result.wrapped_positions_m,
        result.unwrapped_positions_m,
        result.electric_field_v_m,
    )
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError(f"{path}: rollout contains non-finite values")
    return result


def _velocities(positions_m: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    return np.diff(positions_m, axis=0) / np.diff(times_s)[:, None]


def _energy_histories(
    trajectory: Trajectory, prediction: CachedRollout
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    truth_velocity = _velocities(trajectory.unwrapped_positions_m, trajectory.times_s)
    predicted_velocity = _velocities(prediction.unwrapped_positions_m, trajectory.times_s)
    truth_particle = 0.5 * electron_mass * np.sum(
        trajectory.particle_weight[None, :] * truth_velocity**2, axis=1
    )
    predicted_particle = 0.5 * electron_mass * np.sum(
        trajectory.particle_weight[None, :] * predicted_velocity**2, axis=1
    )
    field_factor = 0.5 * epsilon_0 * trajectory.box_length_m
    truth_field = field_factor * np.mean(
        trajectory.electric_field_v_m[1:] ** 2, axis=1
    )
    predicted_field = field_factor * np.mean(
        prediction.electric_field_v_m[1:] ** 2, axis=1
    )
    return (
        truth_particle,
        predicted_particle,
        truth_field,
        predicted_field,
        truth_particle + truth_field,
        predicted_particle + predicted_field,
    )


def compute_horizon_errors(
    trajectory: Trajectory, prediction: CachedRollout
) -> HorizonErrors:
    """Compute every-horizon errors, including the exact final initialization state."""

    start = INITIALIZATION_SNAPSHOTS - 1
    indices = np.arange(start, len(trajectory.times_s))
    predicted_density = deposit_density(
        prediction.wrapped_positions_m[indices],
        trajectory.particle_weight,
        trajectory.box_length_m,
        bins=trajectory.x_grid_m.size,
    )
    truth_density = trajectory.electron_density_m_inv[indices]
    displacement = minimum_image_displacement(
        prediction.wrapped_positions_m[indices]
        - trajectory.wrapped_positions_m[indices],
        trajectory.box_length_m,
    )
    field_scale = max(
        float(np.std(trajectory.electric_field_v_m[INITIALIZATION_SNAPSHOTS:])),
        np.finfo(float).tiny,
    )
    density_scale = max(
        float(np.std(trajectory.electron_density_m_inv[INITIALIZATION_SNAPSHOTS:])),
        np.finfo(float).tiny,
    )
    field_error = prediction.electric_field_v_m[indices] - trajectory.electric_field_v_m[indices]
    density_error = predicted_density - truth_density
    truth_velocity = _velocities(trajectory.unwrapped_positions_m, trajectory.times_s)
    predicted_velocity = _velocities(prediction.unwrapped_positions_m, trajectory.times_s)
    velocity_error = np.asarray(
        [
            wasserstein_distance(predicted_velocity[index - 1], truth_velocity[index - 1])
            / 1000.0
            for index in indices
        ],
        dtype=np.float64,
    )
    return HorizonErrors(
        horizon_ms=(trajectory.times_s[indices] - trajectory.times_s[start]) * 1.0e3,
        position_mse_km2=np.mean((displacement / 1000.0) ** 2, axis=1),
        field_nrmse=np.sqrt(np.mean(field_error**2, axis=1)) / field_scale,
        density_nrmse=np.sqrt(np.mean(density_error**2, axis=1)) / density_scale,
        velocity_wasserstein_km_s=velocity_error,
    )


def _case_paths(
    dataset_root: Path, cache_directory: Path, case_id: str
) -> tuple[Path, Path]:
    return (
        dataset_root / "validation" / f"{case_id}.npz",
        cache_directory / f"{case_id}-rollout.npz",
    )


def collect_horizon_errors(
    records: list[dict[str, Any]], dataset_root: Path, cache_directory: Path
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    horizons: list[np.ndarray] = []
    values: dict[str, list[np.ndarray]] = {
        "position_mse_km2": [],
        "field_nrmse": [],
        "density_nrmse": [],
        "velocity_wasserstein_km_s": [],
    }
    for record in records:
        trajectory_path, rollout_path = _case_paths(
            dataset_root, cache_directory, str(record["case_id"])
        )
        trajectory = Trajectory(trajectory_path)
        prediction = load_cached_rollout(rollout_path, trajectory)
        errors = compute_horizon_errors(trajectory, prediction)
        horizons.append(errors.horizon_ms)
        for key in values:
            values[key].append(getattr(errors, key))
    lengths = {len(horizon) for horizon in horizons}
    if len(lengths) != 1:
        raise ValueError("validation cases have inconsistent horizon counts")
    return np.median(np.stack(horizons), axis=0), {
        key: np.stack(rows) for key, rows in values.items()
    }


def plot_horizon_errors(
    horizon_ms: np.ndarray,
    errors: dict[str, np.ndarray],
    destination: Path,
    *,
    dpi: int,
) -> None:
    panels = (
        ("position_mse_km2", "Periodic position MSE", "km²", False),
        ("field_nrmse", "Electric-field NRMSE", "NRMSE", False),
        ("density_nrmse", "Deposited-density NRMSE", "NRMSE", False),
        (
            "velocity_wasserstein_km_s",
            "Velocity-distribution Wasserstein distance",
            "km s⁻¹",
            False,
        ),
    )
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), sharex=True)
    for axis, (key, title, ylabel, logarithmic) in zip(axes.flat, panels, strict=True):
        values = errors[key]
        lower, median, upper = np.quantile(values, (0.1, 0.5, 0.9), axis=0)
        axis.fill_between(horizon_ms, lower, upper, color=MODEL_COLOR, alpha=0.18)
        axis.plot(horizon_ms, median, color=MODEL_COLOR, linewidth=2.0)
        for row in values:
            axis.plot(horizon_ms, row, color=MODEL_COLOR, alpha=0.07, linewidth=0.6)
        axis.axvline(0.0, color=EPOCH_COLOR, linestyle=":", linewidth=1.2)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.35)
        if logarithmic:
            axis.set_yscale("log")
    for axis in axes[-1]:
        axis.set_xlabel("Forecast horizon after 8-snapshot initialization (ms)")
    figure.suptitle(
        "Autoregressive error growth across all 30 validation cases\n"
        "median, 10th–90th percentile, and individual cases",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def _snapshot_indices(
    trajectory: Trajectory, record: dict[str, Any]
) -> tuple[list[int], list[str], tuple[int, int]]:
    modes = fourier_amplitudes(trajectory.electric_field_v_m)
    fitted_mode = int(record["epoch_fitted_mode"])
    fit = fit_growth_interval(
        trajectory.times_s, modes[:, fitted_mode], mode=fitted_mode
    )
    growth_index = (fit.start_index + fit.stop_index - 1) // 2
    saturation_index = int(np.argmax(modes[:, fitted_mode]))
    indices = [INITIALIZATION_SNAPSHOTS - 1, growth_index, saturation_index, len(trajectory.times_s) - 1]
    labels = ["Initialization end", "Linear growth", "EPOCH saturation", "Final"]
    return indices, labels, (fit.start_index, fit.stop_index)


def _phase_histogram(
    positions_m: np.ndarray,
    velocities_m_s: np.ndarray,
    weights: np.ndarray,
    x_edges_km: np.ndarray,
    velocity_edges_mm_s: np.ndarray,
) -> np.ndarray:
    return np.histogram2d(
        positions_m / 1000.0,
        velocities_m_s / 1.0e6,
        bins=(x_edges_km, velocity_edges_mm_s),
        weights=weights,
    )[0].T


def plot_phase_space(
    trajectory: Trajectory,
    prediction: CachedRollout,
    record: dict[str, Any],
    roles: list[str],
    destination: Path,
    *,
    dpi: int,
) -> None:
    indices, labels, _ = _snapshot_indices(trajectory, record)
    truth_velocity = _velocities(trajectory.unwrapped_positions_m, trajectory.times_s)
    predicted_velocity = _velocities(prediction.unwrapped_positions_m, trajectory.times_s)
    velocity_rows = [truth_velocity[index - 1] for index in indices] + [
        predicted_velocity[index - 1] for index in indices
    ]
    all_velocity = np.concatenate(velocity_rows) / 1.0e6
    lower, upper = np.quantile(all_velocity, (0.0025, 0.9975))
    span = max(float(upper - lower), np.finfo(float).eps)
    velocity_edges = np.linspace(lower - 0.05 * span, upper + 0.05 * span, 129)
    x_edges = np.linspace(0.0, trajectory.box_length_m / 1000.0, 201)

    truth_histograms = []
    predicted_histograms = []
    for index in indices:
        truth_histograms.append(
            _phase_histogram(
                trajectory.wrapped_positions_m[index],
                truth_velocity[index - 1],
                trajectory.particle_weight,
                x_edges,
                velocity_edges,
            )
        )
        predicted_histograms.append(
            _phase_histogram(
                prediction.wrapped_positions_m[index],
                predicted_velocity[index - 1],
                trajectory.particle_weight,
                x_edges,
                velocity_edges,
            )
        )
    positive = np.concatenate(
        [array[array > 0.0] for array in truth_histograms + predicted_histograms]
    )
    density_norm = colors.LogNorm(
        vmin=max(float(np.quantile(positive, 0.02)), np.finfo(float).tiny),
        vmax=float(np.quantile(positive, 0.995)),
    )
    residual_max = max(
        float(np.quantile(np.abs(predicted - truth), 0.995))
        for truth, predicted in zip(
            truth_histograms, predicted_histograms, strict=True
        )
    )
    residual_norm = colors.Normalize(vmin=-residual_max, vmax=residual_max)

    figure, axes = plt.subplots(
        3,
        4,
        figsize=(20.0, 12.5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    density_image = None
    residual_image = None
    for column, (index, label, truth, predicted) in enumerate(
        zip(indices, labels, truth_histograms, predicted_histograms, strict=True)
    ):
        density_image = axes[0, column].pcolormesh(
            x_edges, velocity_edges, truth, cmap=DENSITY_CMAP, norm=density_norm, shading="flat"
        )
        axes[1, column].pcolormesh(
            x_edges, velocity_edges, predicted, cmap=DENSITY_CMAP, norm=density_norm, shading="flat"
        )
        residual_image = axes[2, column].pcolormesh(
            x_edges,
            velocity_edges,
            predicted - truth,
            cmap=RESIDUAL_CMAP,
            norm=residual_norm,
            shading="flat",
        )
        axes[0, column].set_title(
            f"{label}\nt = {trajectory.times_s[index] * 1e3:.1f} ms"
        )
        axes[2, column].set_xlabel("x (km)")
    for row, label in enumerate(("EPOCH", "Model C", "Model C − EPOCH")):
        axes[row, 0].set_ylabel(f"{label}\nvelocity (Mm s⁻¹)")
    assert density_image is not None and residual_image is not None
    figure.colorbar(
        density_image,
        ax=list(axes[:2].flat),
        location="right",
        shrink=0.72,
        pad=0.015,
        label="Weighted phase-space occupancy (log scale)",
    )
    figure.colorbar(
        residual_image,
        ax=list(axes[2].flat),
        location="right",
        shrink=0.8,
        pad=0.015,
        label="Occupancy residual",
    )
    role_text = ", ".join(role.replace("_", " ") for role in roles)
    figure.suptitle(
        f"{trajectory.case_id}: phase-space evolution\nSelection: {role_text}",
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def _spacetime_panel(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    x_extent_km: float,
    times_ms: np.ndarray,
    cmap: str,
    norm: colors.Normalize,
    title: str,
    initialization_time_ms: float,
    fit_times_ms: tuple[float, float],
    saturation_time_ms: float | None,
):
    image = axis.imshow(
        values,
        origin="lower",
        aspect="auto",
        extent=(0.0, x_extent_km, times_ms[0], times_ms[-1]),
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    axis.axhline(initialization_time_ms, color="#f8fafc", linestyle=":", linewidth=1.2)
    axis.axhspan(fit_times_ms[0], fit_times_ms[1], color="#facc15", alpha=0.13)
    if saturation_time_ms is not None:
        axis.axhline(saturation_time_ms, color="#22c55e", linestyle="--", linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("x (km)")
    return image


def plot_case_dynamics(
    trajectory: Trajectory,
    prediction: CachedRollout,
    record: dict[str, Any],
    roles: list[str],
    destination: Path,
    *,
    dpi: int,
) -> None:
    indices, labels, fit_indices = _snapshot_indices(trajectory, record)
    truth_density = trajectory.electron_density_m_inv / (2.0 * trajectory.beam_density_m_inv)
    predicted_density = deposit_density(
        prediction.wrapped_positions_m,
        trajectory.particle_weight,
        trajectory.box_length_m,
        bins=trajectory.x_grid_m.size,
    ) / (2.0 * trajectory.beam_density_m_inv)
    truth_field = trajectory.electric_field_v_m
    predicted_field = prediction.electric_field_v_m
    field_limit = float(
        np.quantile(np.abs(np.concatenate((truth_field[8:].ravel(), predicted_field[8:].ravel()))), 0.995)
    )
    field_limit = max(field_limit, np.finfo(float).tiny)
    field_norm = colors.Normalize(vmin=-field_limit, vmax=field_limit)
    field_residual = predicted_field - truth_field
    field_residual_limit = max(
        float(np.quantile(np.abs(field_residual[8:]), 0.995)), np.finfo(float).tiny
    )
    field_residual_norm = colors.Normalize(
        vmin=-field_residual_limit, vmax=field_residual_limit
    )
    density_values = np.concatenate((truth_density[8:].ravel(), predicted_density[8:].ravel()))
    density_norm = colors.Normalize(
        vmin=float(np.quantile(density_values, 0.005)),
        vmax=float(np.quantile(density_values, 0.995)),
    )
    density_residual = predicted_density - truth_density
    density_residual_limit = max(
        float(np.quantile(np.abs(density_residual[8:]), 0.995)), np.finfo(float).tiny
    )
    density_residual_norm = colors.Normalize(
        vmin=-density_residual_limit, vmax=density_residual_limit
    )

    figure = plt.figure(figsize=(21.0, 18.0))
    grid = figure.add_gridspec(4, 4, height_ratios=(1.0, 1.0, 0.88, 0.82), hspace=0.42, wspace=0.34)
    field_axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    density_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]
    info_axis = figure.add_subplot(grid[:2, 3])
    mode_axis = figure.add_subplot(grid[2, :2])
    energy_axis = figure.add_subplot(grid[2, 2:])
    velocity_axes = [figure.add_subplot(grid[3, column]) for column in range(4)]

    times_ms = trajectory.times_s * 1.0e3
    fit_times_ms = (
        times_ms[fit_indices[0]],
        times_ms[max(fit_indices[0], fit_indices[1] - 1)],
    )
    initialization_time_ms = times_ms[INITIALIZATION_SNAPSHOTS - 1]
    x_extent_km = trajectory.box_length_m / 1000.0
    epoch_saturation_ms = float(record["epoch_saturation_time_s"]) * 1.0e3
    predicted_saturation_ms = float(record["predicted_saturation_time_s"]) * 1.0e3
    field_images = [
        _spacetime_panel(
            field_axes[0], truth_field, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=FIELD_CMAP, norm=field_norm, title="EPOCH electric field",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=epoch_saturation_ms,
        ),
        _spacetime_panel(
            field_axes[1], predicted_field, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=FIELD_CMAP, norm=field_norm, title="Model C electric field",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=predicted_saturation_ms,
        ),
        _spacetime_panel(
            field_axes[2], field_residual, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=RESIDUAL_CMAP, norm=field_residual_norm, title="Electric-field residual",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=None,
        ),
    ]
    density_images = [
        _spacetime_panel(
            density_axes[0], truth_density, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=DENSITY_CMAP, norm=density_norm, title="EPOCH electron density",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=epoch_saturation_ms,
        ),
        _spacetime_panel(
            density_axes[1], predicted_density, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=DENSITY_CMAP, norm=density_norm, title="Model C deposited density",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=predicted_saturation_ms,
        ),
        _spacetime_panel(
            density_axes[2], density_residual, x_extent_km=x_extent_km, times_ms=times_ms,
            cmap=RESIDUAL_CMAP, norm=density_residual_norm, title="Density residual",
            initialization_time_ms=initialization_time_ms, fit_times_ms=fit_times_ms,
            saturation_time_ms=None,
        ),
    ]
    for axis in (field_axes[0], density_axes[0]):
        axis.set_ylabel("time (ms)")
    field_colorbar_axis = field_axes[1].inset_axes((1.03, 0.08, 0.03, 0.84))
    field_residual_colorbar_axis = field_axes[2].inset_axes(
        (1.03, 0.08, 0.03, 0.84)
    )
    density_colorbar_axis = density_axes[1].inset_axes(
        (1.03, 0.08, 0.03, 0.84)
    )
    density_residual_colorbar_axis = density_axes[2].inset_axes(
        (1.03, 0.08, 0.03, 0.84)
    )
    figure.colorbar(field_images[0], cax=field_colorbar_axis, label="E (V m⁻¹)")
    figure.colorbar(
        field_images[2], cax=field_residual_colorbar_axis, label="ΔE (V m⁻¹)"
    )
    figure.colorbar(
        density_images[0], cax=density_colorbar_axis, label="nₑ / nᵢ"
    )
    figure.colorbar(
        density_images[2],
        cax=density_residual_colorbar_axis,
        label="Δ(nₑ / nᵢ)",
    )

    info_axis.axis("off")
    role_lines = "\n".join(f"• {role.replace('_', ' ')}" for role in roles)
    info_axis.text(
        0.0,
        1.0,
        "Selection roles\n" + role_lines + "\n\n"
        f"EPOCH state: {'unstable' if record['epoch_empirical_unstable'] else 'stable'}\n"
        f"Model state: {'unstable' if record['predicted_empirical_unstable'] else 'stable'}\n"
        f"Dominant mode: {record['epoch_dominant_mode']} → {record['predicted_dominant_mode']}\n"
        f"Position MSE: {record['periodic_position_mse_km2']:,.0f} km²\n"
        f"Growth error: {100.0 * record['growth_rate_relative_error']:.2f}%\n"
        f"Model energy drift: {100.0 * record['predicted_total_energy_drift']:.2f}%\n\n"
        "Spacetime markers\n"
        "dotted: initialization end\n"
        "yellow band: EPOCH fit window\n"
        "green dashed: saturation",
        va="top",
        fontsize=11,
        linespacing=1.45,
    )

    truth_modes = fourier_amplitudes(truth_field)
    predicted_modes = fourier_amplitudes(predicted_field)
    mode_candidates = {
        int(record["epoch_fitted_mode"]),
        int(record["epoch_dominant_mode"]),
        int(record["predicted_dominant_mode"]),
    }
    fit_slice = slice(fit_indices[0], fit_indices[1])
    ranked = np.argsort(np.max(truth_modes[fit_slice, 1:31], axis=0))[::-1] + 1
    for mode in ranked:
        mode_candidates.add(int(mode))
        if len(mode_candidates) >= 4:
            break
    mode_linestyles = ("-", "--", "-.", ":")
    for mode, linestyle in zip(sorted(mode_candidates)[:4], mode_linestyles, strict=True):
        mode_axis.plot(times_ms, truth_modes[:, mode], color=EPOCH_COLOR, linestyle=linestyle, linewidth=1.5)
        mode_axis.plot(times_ms, predicted_modes[:, mode], color=MODEL_COLOR, linestyle=linestyle, linewidth=1.5)
        mode_axis.text(times_ms[-1] * 1.005, predicted_modes[-1, mode], f"m{mode}", fontsize=8, color=MODEL_COLOR)
    mode_axis.axvline(initialization_time_ms, color=EPOCH_COLOR, linestyle=":", linewidth=1.0)
    mode_axis.axvspan(*fit_times_ms, color="#facc15", alpha=0.13)
    mode_axis.set_yscale("log")
    mode_axis.set_title("Electric-field Fourier amplitudes")
    mode_axis.set_xlabel("time (ms)")
    mode_axis.set_ylabel("amplitude (V m⁻¹)")
    mode_axis.grid(True, alpha=0.25, which="both")
    mode_axis.legend(
        handles=[
            Line2D([], [], color=EPOCH_COLOR, label="EPOCH"),
            Line2D([], [], color=MODEL_COLOR, label="Model C"),
        ],
        loc="best",
    )

    energies = _energy_histories(trajectory, prediction)
    truth_particle, predicted_particle, truth_field_energy, predicted_field_energy, truth_total, predicted_total = energies
    baseline_index = INITIALIZATION_SNAPSHOTS - 2
    baseline = truth_total[baseline_index]
    energy_times_ms = trajectory.times_s[1:] * 1.0e3
    component_styles = (("total", "-", truth_total, predicted_total), ("particle", "--", truth_particle, predicted_particle), ("field", ":", truth_field_energy, predicted_field_energy))
    for label, linestyle, truth_component, predicted_component in component_styles:
        truth_change = (truth_component - truth_component[baseline_index]) / baseline
        predicted_change = (predicted_component - predicted_component[baseline_index]) / baseline
        energy_axis.plot(energy_times_ms, truth_change, color=EPOCH_COLOR, linestyle=linestyle, linewidth=1.5)
        energy_axis.plot(energy_times_ms, predicted_change, color=MODEL_COLOR, linestyle=linestyle, linewidth=1.5)
    energy_axis.axvline(initialization_time_ms, color=EPOCH_COLOR, linestyle=":", linewidth=1.0)
    energy_axis.axhline(0.0, color="#9ca3af", linewidth=0.8)
    energy_axis.set_yscale("symlog", linthresh=1.0e-5)
    energy_axis.set_title("Energy changes normalized by initial EPOCH total")
    energy_axis.set_xlabel("time (ms)")
    energy_axis.set_ylabel("Δenergy / E₀")
    energy_axis.grid(True, alpha=0.25, which="both")
    energy_axis.legend(
        handles=[
            Line2D([], [], color=EPOCH_COLOR, label="EPOCH"),
            Line2D([], [], color=MODEL_COLOR, label="Model C"),
            Line2D([], [], color="#6b7280", linestyle="-", label="total"),
            Line2D([], [], color="#6b7280", linestyle="--", label="particle"),
            Line2D([], [], color="#6b7280", linestyle=":", label="field"),
        ],
        ncol=2,
        loc="best",
    )

    truth_velocity = _velocities(trajectory.unwrapped_positions_m, trajectory.times_s) / 1.0e6
    predicted_velocity = _velocities(prediction.unwrapped_positions_m, trajectory.times_s) / 1.0e6
    selected_velocity = np.concatenate(
        [truth_velocity[index - 1] for index in indices]
        + [predicted_velocity[index - 1] for index in indices]
    )
    velocity_range = np.quantile(selected_velocity, (0.001, 0.999))
    velocity_bins = np.linspace(*velocity_range, 81)
    for axis, index, label in zip(velocity_axes, indices, labels, strict=True):
        axis.hist(
            truth_velocity[index - 1], bins=velocity_bins, weights=trajectory.particle_weight,
            density=True, histtype="step", color=EPOCH_COLOR, linewidth=1.6, label="EPOCH",
        )
        axis.hist(
            predicted_velocity[index - 1], bins=velocity_bins, weights=trajectory.particle_weight,
            density=True, histtype="step", color=MODEL_COLOR, linewidth=1.6, label="Model C",
        )
        distance = wasserstein_distance(
            truth_velocity[index - 1], predicted_velocity[index - 1]
        )
        axis.set_title(f"{label}: W₁ = {distance:.1f} km s⁻¹")
        axis.set_xlabel("velocity (Mm s⁻¹)")
        axis.grid(True, alpha=0.25)
    velocity_axes[0].set_ylabel("weighted PDF")
    velocity_axes[-1].legend(loc="best")

    figure.suptitle(
        f"{trajectory.case_id}: field, density, modes, energy, and velocity distributions",
        fontsize=16,
        fontweight="bold",
    )
    figure.subplots_adjust(
        left=0.055,
        right=0.97,
        bottom=0.055,
        top=0.94,
        hspace=0.42,
        wspace=0.34,
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def plot_all_case_atlas(
    records: list[dict[str, Any]],
    dataset_root: Path,
    cache_directory: Path,
    destination: Path,
    *,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(6, 5, figsize=(18.0, 20.0), sharex=True)
    for axis, record in zip(axes.flat, records, strict=True):
        trajectory_path, rollout_path = _case_paths(
            dataset_root, cache_directory, str(record["case_id"])
        )
        trajectory = Trajectory(trajectory_path)
        prediction = load_cached_rollout(rollout_path, trajectory)
        truth_rms = np.sqrt(np.mean(trajectory.electric_field_v_m**2, axis=1))
        predicted_rms = np.sqrt(np.mean(prediction.electric_field_v_m**2, axis=1))
        axis.plot(trajectory.times_s * 1.0e3, truth_rms, color=EPOCH_COLOR, linewidth=1.2)
        axis.plot(trajectory.times_s * 1.0e3, predicted_rms, color=MODEL_COLOR, linewidth=1.2)
        axis.axvline(
            trajectory.times_s[INITIALIZATION_SNAPSHOTS - 1] * 1.0e3,
            color="#9ca3af",
            linestyle=":",
            linewidth=0.8,
        )
        state = "unstable" if record["epoch_empirical_unstable"] else "stable"
        mode = "mode exact" if record["epoch_dominant_mode"] == record["predicted_dominant_mode"] else "mode miss"
        axis.set_title(f"{record['case_id']} | {state} | {mode}", fontsize=8)
        axis.set_yscale("log")
        axis.grid(True, alpha=0.2, which="both")
    for axis in axes[-1]:
        axis.set_xlabel("time (ms)")
    for axis in axes[:, 0]:
        axis.set_ylabel("field RMS (V m⁻¹)")
    figure.legend(
        handles=[
            Line2D([], [], color=EPOCH_COLOR, label="EPOCH"),
            Line2D([], [], color=MODEL_COLOR, label="Model C"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.987),
    )
    figure.suptitle(
        "All-case electric-field atlas\n30 validation trajectories; scalar-only selection cannot hide failures",
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.02, 0.02, 0.99, 0.965))
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_phase2_data(
    path: Path,
    frozen_records: list[dict[str, Any]],
    cached_records: list[dict[str, Any]],
    selections: list[dict[str, Any]],
    horizon_ms: np.ndarray,
    errors: dict[str, np.ndarray],
) -> None:
    arrays: dict[str, np.ndarray] = {
        "case_id": np.asarray([record["case_id"] for record in frozen_records]),
        "horizon_ms": horizon_ms,
        "selected_role": np.asarray([selection["role"] for selection in selections]),
        "selected_case_id": np.asarray(
            [selection["case_id"] for selection in selections]
        ),
        "frozen_case_periodic_position_mse_km2": np.asarray(
            [record["periodic_position_mse_km2"] for record in frozen_records],
            dtype=np.float64,
        ),
        "cached_case_periodic_position_mse_km2": np.asarray(
            [record["periodic_position_mse_km2"] for record in cached_records],
            dtype=np.float64,
        ),
        "frozen_case_predicted_total_energy_drift": np.asarray(
            [record["predicted_total_energy_drift"] for record in frozen_records],
            dtype=np.float64,
        ),
        "cached_case_predicted_total_energy_drift": np.asarray(
            [record["predicted_total_energy_drift"] for record in cached_records],
            dtype=np.float64,
        ),
    }
    arrays.update({f"horizon_{key}": value for key, value in errors.items()})
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def generate_phase2(
    dataset_root: Path,
    cache_directory: Path,
    validation_path: Path,
    checkpoint_path: Path,
    output_directory: Path,
    *,
    dpi: int = 160,
) -> list[Path]:
    frozen_records = load_validation_records(validation_path)
    case_ids = [str(record["case_id"]) for record in frozen_records]
    missing = [
        case_id
        for case_id in case_ids
        if not _case_paths(dataset_root, cache_directory, case_id)[1].exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)} cached rollouts; first missing case: {missing[0]}"
        )
    cached_records = load_cached_metric_records(cache_directory, case_ids)
    output_directory.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    selections = select_representative_cases(frozen_records)
    reproduction = compare_rollout_records(frozen_records, cached_records)
    _write_json(output_directory / "selection.json", selections)
    _write_json(output_directory / "rollout-reproduction.json", reproduction)
    horizon_ms, errors = collect_horizon_errors(
        frozen_records, dataset_root, cache_directory
    )
    _write_phase2_data(
        output_directory / "phase2-data.npz",
        frozen_records,
        cached_records,
        selections,
        horizon_ms,
        errors,
    )

    outputs = [
        output_directory / "selection.json",
        output_directory / "rollout-reproduction.json",
        output_directory / "phase2-data.npz",
        output_directory / "horizon-errors.png",
        output_directory / "all-case-field-atlas.png",
    ]
    plot_horizon_errors(horizon_ms, errors, outputs[3], dpi=dpi)
    plot_all_case_atlas(
        cached_records, dataset_root, cache_directory, outputs[4], dpi=dpi
    )

    record_by_id = {
        str(record["case_id"]): record for record in cached_records
    }
    roles_by_case: dict[str, list[str]] = {}
    for selection in selections:
        roles_by_case.setdefault(str(selection["case_id"]), []).append(
            str(selection["role"])
        )
    for case_id in sorted(roles_by_case):
        trajectory_path, rollout_path = _case_paths(
            dataset_root, cache_directory, case_id
        )
        trajectory = Trajectory(trajectory_path)
        prediction = load_cached_rollout(rollout_path, trajectory)
        phase_path = output_directory / f"{case_id}-phase-space.png"
        dynamics_path = output_directory / f"{case_id}-dynamics.png"
        plot_phase_space(
            trajectory,
            prediction,
            record_by_id[case_id],
            roles_by_case[case_id],
            phase_path,
            dpi=dpi,
        )
        plot_case_dynamics(
            trajectory,
            prediction,
            record_by_id[case_id],
            roles_by_case[case_id],
            dynamics_path,
            dpi=dpi,
        )
        outputs.extend((phase_path, dynamics_path))

    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "validation_case_count": len(frozen_records),
        "selection_role_count": len(selections),
        "selected_unique_case_count": len(roles_by_case),
        "selected_case_ids": sorted(roles_by_case),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "validation_records": str(validation_path),
        "cached_rollout_metrics": str(cache_directory / "*-metrics.json"),
        "selection_source": "frozen validation records",
        "figure_annotation_source": "fresh cached rollout metrics",
        "dataset_root": str(dataset_root),
        "rollout_cache": str(cache_directory),
        "cache_contents": [
            "times_s",
            "wrapped_positions_m",
            "unwrapped_positions_m",
            "electric_field_v_m",
        ],
        "derived_products": [
            "deposited_density",
            "particle_velocity",
            "particle_field_total_energy",
            "electric_field_fourier_amplitudes",
            "horizon_errors",
        ],
        "outputs": [path.name for path in outputs],
    }
    manifest_path = output_directory / "manifest.json"
    _write_json(manifest_path, manifest)
    outputs.append(manifest_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/primary"),
    )
    parser.add_argument(
        "--cache-directory",
        type=Path,
        default=Path("runs/v2.1/rollouts-step-050000"),
    )
    parser.add_argument(
        "--validation-records",
        type=Path,
        default=Path(
            "runs/v2.1/ladder-seed-250300275/validation-step-050000.json"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/v2.1/ladder-seed-250300275/step-050000.pt"),
    )
    parser.add_argument(
        "--output-directory", type=Path, default=Path("figures/phase2")
    )
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    for output in generate_phase2(
        args.dataset_root,
        args.cache_directory,
        args.validation_records,
        args.checkpoint,
        args.output_directory,
        dpi=args.dpi,
    ):
        print(output)


if __name__ == "__main__":
    main()
