"""Generate artifact-only Model C v2.1 training and validation figures."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.ndimage import percentile_filter

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EPOCH_COLOR = "#252525"
MODEL_COLOR = "#2563eb"
FIELD_COLOR = "#d97706"
ERROR_COLOR = "#c026d3"
SECONDARY_COLOR = "#059669"
GRID_COLOR = "#d1d5db"
REJECTED_COLOR = "#dc2626"

POSITION_GATE_KM2 = 9492.67
GROWTH_GATE = 0.15
ENERGY_GATE_RATIO = 10.0


@dataclass(frozen=True, slots=True)
class TrainingSeries:
    step: np.ndarray
    elapsed_s: np.ndarray
    learning_rate: np.ndarray
    acceleration_loss: np.ndarray
    field_loss: np.ndarray
    teacher_step: np.ndarray
    teacher_acceleration_ratio: np.ndarray
    teacher_field_ratio: np.ndarray
    teacher_acceleration_mse: np.ndarray
    teacher_field_mse: np.ndarray


@dataclass(frozen=True, slots=True)
class Milestone:
    step: int
    teacher: dict[str, Any]
    summary: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_training_series(path: Path) -> TrainingSeries:
    """Load a complete, contiguous training JSONL without retaining raw records."""

    step: list[int] = []
    elapsed_s: list[float] = []
    learning_rate: list[float] = []
    acceleration_loss: list[float] = []
    field_loss: list[float] = []
    teacher_step: list[int] = []
    teacher_acceleration_ratio: list[float] = []
    teacher_field_ratio: list[float] = []
    teacher_acceleration_mse: list[float] = []
    teacher_field_mse: list[float] = []

    with path.open(encoding="utf-8") as source:
        for expected_step, line in enumerate(source, start=1):
            record = json.loads(line)
            observed_step = int(record["step"])
            if observed_step != expected_step:
                raise ValueError(
                    f"training log is not contiguous at line {expected_step}: "
                    f"observed step {observed_step}"
                )
            step.append(observed_step)
            elapsed_s.append(float(record["elapsed_s"]))
            learning_rate.append(float(record["learning_rate"]))
            acceleration_loss.append(float(record["acceleration_loss"]))
            field_loss.append(float(record["field_loss"]))
            teacher = record.get("teacher_validation")
            if teacher is not None:
                teacher_step.append(observed_step)
                teacher_acceleration_ratio.append(
                    float(teacher["acceleration_mse_to_persistence_ratio"])
                )
                teacher_field_ratio.append(
                    float(teacher["field_mse_to_persistence_ratio"])
                )
                teacher_acceleration_mse.append(
                    float(teacher["median_normalized_acceleration_mse"])
                )
                teacher_field_mse.append(
                    float(teacher["median_normalized_field_mse"])
                )

    if not step:
        raise ValueError(f"training log is empty: {path}")
    if np.any(np.diff(np.asarray(elapsed_s)) < 0.0):
        raise ValueError("training elapsed time must be monotonic")

    return TrainingSeries(
        step=np.asarray(step, dtype=np.int64),
        elapsed_s=np.asarray(elapsed_s, dtype=np.float64),
        learning_rate=np.asarray(learning_rate, dtype=np.float64),
        acceleration_loss=np.asarray(acceleration_loss, dtype=np.float64),
        field_loss=np.asarray(field_loss, dtype=np.float64),
        teacher_step=np.asarray(teacher_step, dtype=np.int64),
        teacher_acceleration_ratio=np.asarray(
            teacher_acceleration_ratio, dtype=np.float64
        ),
        teacher_field_ratio=np.asarray(teacher_field_ratio, dtype=np.float64),
        teacher_acceleration_mse=np.asarray(
            teacher_acceleration_mse, dtype=np.float64
        ),
        teacher_field_mse=np.asarray(teacher_field_mse, dtype=np.float64),
    )


def load_milestones(ladder_directory: Path) -> list[Milestone]:
    milestones: list[Milestone] = []
    for path in sorted(ladder_directory.glob("validation-step-*.json")):
        payload = _read_json(path)
        milestones.append(
            Milestone(
                step=int(payload["step"]),
                teacher=payload["teacher_validation"],
                summary=payload["summary"],
            )
        )
    if not milestones:
        raise ValueError(f"no milestone validations found in {ladder_directory}")
    steps = [milestone.step for milestone in milestones]
    if steps != sorted(set(steps)):
        raise ValueError("milestone validation steps must be sorted and unique")
    return milestones


def load_final_records(ladder_directory: Path) -> tuple[int, list[dict[str, Any]]]:
    paths = sorted(ladder_directory.glob("validation-step-*.json"))
    if not paths:
        raise ValueError(f"no validation records found in {ladder_directory}")
    payload = _read_json(paths[-1])
    records = list(payload["records"])
    if not records:
        raise ValueError("final validation contains no case records")
    case_ids = [str(record["case_id"]) for record in records]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("final validation contains duplicate case identifiers")
    return int(payload["step"]), records


def dominant_mode_confusion(
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    modes = np.asarray(
        sorted(
            {
                int(record[key])
                for record in records
                for key in ("epoch_dominant_mode", "predicted_dominant_mode")
            }
        ),
        dtype=np.int64,
    )
    index = {int(mode): position for position, mode in enumerate(modes)}
    matrix = np.zeros((len(modes), len(modes)), dtype=np.int64)
    for record in records:
        truth = index[int(record["epoch_dominant_mode"])]
        prediction = index[int(record["predicted_dominant_mode"])]
        matrix[truth, prediction] += 1
    return modes, matrix


def stability_confusion(records: list[dict[str, Any]]) -> np.ndarray:
    """Return rows=EPOCH and columns=Model C in stable, unstable order."""

    matrix = np.zeros((2, 2), dtype=np.int64)
    for record in records:
        truth = int(bool(record["epoch_empirical_unstable"]))
        prediction = int(bool(record["predicted_empirical_unstable"]))
        matrix[truth, prediction] += 1
    return matrix


def _rolling_quantiles(
    values: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if window < 1:
        raise ValueError("smoothing window must be positive")
    if window % 2 == 0:
        window += 1
    size = min(window, len(values) if len(values) % 2 else len(values) - 1)
    size = max(size, 1)
    return (
        percentile_filter(values, 10.0, size=size, mode="nearest"),
        percentile_filter(values, 50.0, size=size, mode="nearest"),
        percentile_filter(values, 90.0, size=size, mode="nearest"),
    )


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": "#4b5563",
            "axes.grid": True,
            "axes.labelcolor": "#111827",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "font.size": 10,
            "grid.alpha": 0.45,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
        }
    )


def _panel_title(axis: plt.Axes, letter: str, title: str) -> None:
    axis.set_title(f"({letter})  {title}", pad=9)


def _positive(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, np.finfo(np.float64).tiny)


def _plot_smoothed_loss(
    axis: plt.Axes,
    step: np.ndarray,
    values: np.ndarray,
    *,
    color: str,
    title: str,
    letter: str,
    window: int,
) -> None:
    lower, median, upper = _rolling_quantiles(values, window)
    stride = max(1, len(step) // 5000)
    axis.plot(
        step[::stride],
        _positive(values[::stride]),
        color=color,
        alpha=0.10,
        linewidth=0.45,
        rasterized=True,
        label="per-update loss",
    )
    axis.fill_between(
        step,
        _positive(lower),
        _positive(upper),
        color=color,
        alpha=0.18,
        linewidth=0,
        label="rolling 10–90%",
    )
    axis.plot(
        step,
        _positive(median),
        color=color,
        linewidth=1.5,
        label="rolling median",
    )
    axis.set_yscale("log")
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("normalized MSE")
    axis.legend(loc="upper right", fontsize=8)
    _panel_title(axis, letter, title)


def plot_training_dynamics(
    training: TrainingSeries,
    milestones: list[Milestone],
    destination: Path,
    *,
    dpi: int,
    smoothing_window: int,
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(14.5, 12.5), constrained_layout=True)
    _plot_smoothed_loss(
        axes[0, 0],
        training.step,
        training.acceleration_loss,
        color=MODEL_COLOR,
        title="Particle-acceleration training loss",
        letter="a",
        window=smoothing_window,
    )
    _plot_smoothed_loss(
        axes[0, 1],
        training.step,
        training.field_loss,
        color=FIELD_COLOR,
        title="Electric-field training loss",
        letter="b",
        window=smoothing_window,
    )

    teacher_axis = axes[1, 0]
    teacher_axis.plot(
        training.teacher_step,
        _positive(training.teacher_acceleration_ratio),
        color=MODEL_COLOR,
        marker="o",
        markersize=2.6,
        linewidth=1.2,
        label="acceleration / persistence",
    )
    teacher_axis.plot(
        training.teacher_step,
        _positive(training.teacher_field_ratio),
        color=FIELD_COLOR,
        marker="o",
        markersize=2.6,
        linewidth=1.2,
        label="field / persistence",
    )
    teacher_axis.axhline(1.0, color=EPOCH_COLOR, linestyle="--", linewidth=1.0)
    teacher_axis.set_xscale("log")
    teacher_axis.set_yscale("log")
    teacher_axis.set_xlabel("optimizer step")
    teacher_axis.set_ylabel("MSE / persistence MSE")
    teacher_axis.legend(fontsize=8)
    _panel_title(teacher_axis, "c", "Teacher-forced validation")

    milestone_steps = np.asarray([item.step for item in milestones])
    summaries = [item.summary for item in milestones]
    error_axis = axes[1, 1]
    normalized_errors = {
        "position / gate": np.asarray(
            [item["median_periodic_position_mse_km2"] for item in summaries]
        )
        / POSITION_GATE_KM2,
        "growth / gate": np.asarray(
            [item["median_unstable_growth_relative_error"] for item in summaries]
        )
        / GROWTH_GATE,
        "energy drift / gate": np.asarray(
            [item["energy_drift_magnitude_ratio"] for item in summaries]
        )
        / ENERGY_GATE_RATIO,
    }
    for (label, values), color in zip(
        normalized_errors.items(),
        (MODEL_COLOR, SECONDARY_COLOR, ERROR_COLOR),
        strict=True,
    ):
        error_axis.plot(
            milestone_steps,
            values,
            marker="o",
            linewidth=1.6,
            color=color,
            label=label,
        )
    error_axis.axhline(1.0, color=EPOCH_COLOR, linestyle="--", linewidth=1.0)
    error_axis.set_xscale("log")
    error_axis.set_yscale("log")
    error_axis.set_xlabel("optimizer step")
    error_axis.set_ylabel("metric / gate (lower is better)")
    error_axis.legend(fontsize=8)
    _panel_title(error_axis, "d", "Autoregressive error gates")

    accuracy_axis = axes[2, 0]
    accuracy_axis.plot(
        milestone_steps,
        [item["stability_classification_accuracy"] for item in summaries],
        marker="o",
        color=MODEL_COLOR,
        label="stability accuracy",
    )
    accuracy_axis.plot(
        milestone_steps,
        [item["dominant_mode_exact_accuracy"] for item in summaries],
        marker="o",
        color=FIELD_COLOR,
        label="exact dominant mode",
    )
    accuracy_axis.plot(
        milestone_steps,
        [item["dominant_mode_adjacent_accuracy"] for item in summaries],
        marker="o",
        color=SECONDARY_COLOR,
        label="exact or adjacent mode",
    )
    accuracy_axis.plot(
        milestone_steps,
        [item["stability_majority_class_baseline"] for item in summaries],
        color=EPOCH_COLOR,
        linestyle="--",
        linewidth=1.0,
        label="stability majority baseline",
    )
    accuracy_axis.set_xscale("log")
    accuracy_axis.set_ylim(0.0, 1.03)
    accuracy_axis.set_xlabel("optimizer step")
    accuracy_axis.set_ylabel("fraction of validation cases")
    accuracy_axis.legend(fontsize=8, ncol=2)
    _panel_title(accuracy_axis, "e", "Classification and mode accuracy")

    elapsed_axis = axes[2, 1]
    elapsed_axis.plot(
        training.step,
        training.elapsed_s / 3600.0,
        color=MODEL_COLOR,
        linewidth=1.5,
    )
    for milestone in milestones:
        elapsed_axis.axvline(
            milestone.step, color=GRID_COLOR, linewidth=0.8, linestyle="--"
        )
    elapsed_axis.set_xlabel("optimizer step")
    elapsed_axis.set_ylabel("cumulative training time (hours)")
    _panel_title(elapsed_axis, "f", "Observed training wall time")

    figure.suptitle(
        "Model C v2.1 training dynamics — seed 250300275",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def _mode_correct(record: dict[str, Any]) -> bool:
    return int(record["epoch_dominant_mode"]) == int(
        record["predicted_dominant_mode"]
    )


def _case_marker(record: dict[str, Any]) -> str:
    return "^" if bool(record["epoch_empirical_unstable"]) else "o"


def _scatter_cases(
    axis: plt.Axes,
    records: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    *,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
) -> None:
    for record in records:
        x_value = record.get(x_key)
        y_value = record.get(y_key)
        if x_value is None or y_value is None:
            continue
        correct = _mode_correct(record)
        axis.scatter(
            float(x_value) * x_scale,
            float(y_value) * y_scale,
            marker=_case_marker(record),
            s=48,
            facecolor=MODEL_COLOR if correct else "white",
            edgecolor=MODEL_COLOR,
            linewidth=1.2,
            alpha=0.9,
            zorder=3,
        )


def _case_legend() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=MODEL_COLOR,
            markeredgecolor=MODEL_COLOR,
            label="stable; exact mode",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=MODEL_COLOR,
            markeredgecolor=MODEL_COLOR,
            label="unstable; exact mode",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=MODEL_COLOR,
            label="mode miss",
        ),
    ]

def _growth_case_legend() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=MODEL_COLOR,
            markeredgecolor=MODEL_COLOR,
            label="exact mode",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="white",
            markeredgecolor=MODEL_COLOR,
            label="mode miss",
        ),
    ]



def _annotate_matrix(axis: plt.Axes, matrix: np.ndarray) -> None:
    maximum = max(int(matrix.max()), 1)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            if value:
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > maximum / 2 else EPOCH_COLOR,
                    fontweight="bold",
                )


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.sort(values[np.isfinite(values)])
    return finite, np.arange(1, len(finite) + 1) / len(finite)


def plot_validation_overview(
    records: list[dict[str, Any]], destination: Path, *, dpi: int
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(16.0, 9.5), constrained_layout=True)

    unstable = [
        record
        for record in records
        if bool(record["epoch_empirical_unstable"])
        and record.get("growth_rate_relative_error") is not None
    ]
    parity_axis = axes[0, 0]
    for record in unstable:
        parity_axis.errorbar(
            float(record["epoch_growth_rate_s_inv"]),
            float(record["predicted_growth_rate_s_inv"]),
            xerr=float(record["epoch_growth_standard_error_s_inv"]),
            yerr=float(record["predicted_growth_standard_error_s_inv"]),
            marker="^",
            markersize=6,
            markerfacecolor=MODEL_COLOR if _mode_correct(record) else "white",
            markeredgecolor=MODEL_COLOR,
            ecolor="#9ca3af",
            elinewidth=0.8,
            capsize=1.5,
            linestyle="none",
        )
    growth_values = np.asarray(
        [
            float(record[key])
            for record in unstable
            for key in ("epoch_growth_rate_s_inv", "predicted_growth_rate_s_inv")
        ]
    )
    lower = float(growth_values.min())
    upper = float(growth_values.max())
    padding = 0.05 * (upper - lower)
    parity_axis.plot(
        [lower - padding, upper + padding],
        [lower - padding, upper + padding],
        color=EPOCH_COLOR,
        linestyle="--",
        linewidth=1.0,
    )
    parity_axis.set_xlabel(r"EPOCH growth rate (s$^{-1}$)")
    parity_axis.set_ylabel(r"Model C growth rate (s$^{-1}$)")
    parity_axis.legend(handles=_growth_case_legend(), fontsize=8)
    _panel_title(parity_axis, "a", "Unstable-case growth parity")

    residual_axis = axes[0, 1]
    sorted_unstable = sorted(
        unstable, key=lambda item: float(item["epoch_growth_rate_s_inv"])
    )
    residual = 100.0 * np.asarray(
        [
            (
                float(record["predicted_growth_rate_s_inv"])
                - float(record["epoch_growth_rate_s_inv"])
            )
            / float(record["epoch_growth_rate_s_inv"])
            for record in sorted_unstable
        ]
    )
    residual_axis.axhspan(-15.0, 15.0, color=SECONDARY_COLOR, alpha=0.10)
    residual_axis.axhline(0.0, color=EPOCH_COLOR, linestyle="--", linewidth=1.0)
    for index, (record, value) in enumerate(
        zip(sorted_unstable, residual, strict=True), start=1
    ):
        residual_axis.scatter(
            index,
            value,
            marker="^",
            facecolor=MODEL_COLOR if _mode_correct(record) else "white",
            edgecolor=MODEL_COLOR,
            s=48,
        )
    residual_axis.set_xlabel("unstable validation case (sorted by EPOCH growth)")
    residual_axis.set_ylabel("growth-rate residual (%)")
    _panel_title(residual_axis, "b", "Growth residuals; shaded region is ±15%")

    modes, mode_matrix = dominant_mode_confusion(records)
    mode_axis = axes[0, 2]
    mode_image = mode_axis.imshow(mode_matrix, cmap="Blues", origin="lower")
    _annotate_matrix(mode_axis, mode_matrix)
    mode_axis.set_xticks(np.arange(len(modes)), labels=modes)
    mode_axis.set_yticks(np.arange(len(modes)), labels=modes)
    mode_axis.set_xlabel("Model C dominant mode")
    mode_axis.set_ylabel("EPOCH dominant mode")
    figure.colorbar(mode_image, ax=mode_axis, fraction=0.046, label="case count")
    _panel_title(mode_axis, "c", "Dominant-mode confusion")

    stability_matrix = stability_confusion(records)
    stability_axis = axes[1, 0]
    stability_image = stability_axis.imshow(
        stability_matrix, cmap="Blues", origin="upper", vmin=0
    )
    _annotate_matrix(stability_axis, stability_matrix)
    labels = ("stable", "unstable")
    stability_axis.set_xticks((0, 1), labels=labels)
    stability_axis.set_yticks((0, 1), labels=labels)
    stability_axis.set_xlabel("Model C classification")
    stability_axis.set_ylabel("EPOCH classification")
    figure.colorbar(
        stability_image, ax=stability_axis, fraction=0.046, label="case count"
    )
    _panel_title(stability_axis, "d", "Stability confusion")

    aligned_axis = axes[1, 1]
    _scatter_cases(
        aligned_axis,
        records,
        "electric_field_nrmse",
        "translation_aligned_field_nrmse",
    )
    field_values = np.asarray(
        [
            float(record[key])
            for record in records
            for key in ("electric_field_nrmse", "translation_aligned_field_nrmse")
        ]
    )
    limit = float(field_values.max()) * 1.05
    aligned_axis.plot([0.0, limit], [0.0, limit], color=EPOCH_COLOR, linestyle="--")
    aligned_axis.set_xlim(0.0, limit)
    aligned_axis.set_ylim(0.0, limit)
    aligned_axis.set_xlabel("raw electric-field NRMSE")
    aligned_axis.set_ylabel("translation-aligned field NRMSE")
    aligned_axis.legend(handles=_case_legend(), fontsize=8)
    _panel_title(aligned_axis, "e", "Periodic phase alignment")

    distribution_axis = axes[1, 2]
    ecdf_metrics = (
        ("electric_field_nrmse", "raw field", MODEL_COLOR),
        ("translation_aligned_field_nrmse", "aligned field", FIELD_COLOR),
        ("density_nrmse", "density", SECONDARY_COLOR),
        ("field_spectrum_nrmse", "field spectrum", ERROR_COLOR),
        ("density_spectrum_nrmse", "density spectrum", "#7c3aed"),
    )
    for key, label, color in ecdf_metrics:
        x, y = _ecdf(np.asarray([float(record[key]) for record in records]))
        distribution_axis.step(x, y, where="post", color=color, label=label)
    distribution_axis.set_xlabel("NRMSE")
    distribution_axis.set_ylabel("fraction of validation cases ≤ value")
    distribution_axis.set_ylim(0.0, 1.02)
    distribution_axis.legend(fontsize=8)
    _panel_title(distribution_axis, "f", "Case-level normalized errors")

    figure.suptitle(
        "Model C v2.1 — 50,000-step validation overview",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def plot_validation_distributions(
    records: list[dict[str, Any]], destination: Path, *, dpi: int
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), constrained_layout=True)

    position, position_y = _ecdf(
        np.asarray([float(record["periodic_position_mse_km2"]) for record in records])
    )
    axes[0, 0].step(position, position_y, where="post", color=MODEL_COLOR)
    axes[0, 0].axvline(POSITION_GATE_KM2, color=EPOCH_COLOR, linestyle="--")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel(r"periodic position MSE (km$^2$)")
    axes[0, 0].set_ylabel("ECDF")
    _panel_title(axes[0, 0], "a", "Position error")

    growth = 100.0 * np.asarray(
        [
            float(record["growth_rate_relative_error"])
            for record in records
            if record.get("growth_rate_relative_error") is not None
            and bool(record["epoch_empirical_unstable"])
        ]
    )
    growth_x, growth_y = _ecdf(growth)
    axes[0, 1].step(growth_x, growth_y, where="post", color=MODEL_COLOR)
    axes[0, 1].axvline(100.0 * GROWTH_GATE, color=EPOCH_COLOR, linestyle="--")
    axes[0, 1].set_xlabel("unstable-case growth-rate error (%)")
    axes[0, 1].set_ylabel("ECDF")
    _panel_title(axes[0, 1], "b", "Growth-rate error")

    for key, label, color in (
        ("electric_field_nrmse", "raw field", MODEL_COLOR),
        ("translation_aligned_field_nrmse", "aligned field", FIELD_COLOR),
        ("density_nrmse", "density", SECONDARY_COLOR),
    ):
        x, y = _ecdf(np.asarray([float(record[key]) for record in records]))
        axes[0, 2].step(x, y, where="post", color=color, label=label)
    axes[0, 2].set_xlabel("state NRMSE")
    axes[0, 2].set_ylabel("ECDF")
    axes[0, 2].legend(fontsize=8)
    _panel_title(axes[0, 2], "c", "State-space errors")

    for key, label, color in (
        ("field_spectrum_nrmse", "field spectrum", MODEL_COLOR),
        ("density_spectrum_nrmse", "density spectrum", FIELD_COLOR),
    ):
        x, y = _ecdf(np.asarray([float(record[key]) for record in records]))
        axes[1, 0].step(x, y, where="post", color=color, label=label)
    axes[1, 0].set_xlabel("spectrum NRMSE")
    axes[1, 0].set_ylabel("ECDF")
    axes[1, 0].legend(fontsize=8)
    _panel_title(axes[1, 0], "d", "Spectral errors")

    for key, label, color in (
        ("velocity_rmse_m_s", "velocity RMSE", MODEL_COLOR),
        ("final_velocity_wasserstein_m_s", "final Wasserstein", FIELD_COLOR),
    ):
        x, y = _ecdf(
            np.asarray([float(record[key]) / 1.0e6 for record in records])
        )
        axes[1, 1].step(x, y, where="post", color=color, label=label)
    axes[1, 1].set_xlabel(r"velocity error ($10^6$ m/s)")
    axes[1, 1].set_ylabel("ECDF")
    axes[1, 1].legend(fontsize=8)
    _panel_title(axes[1, 1], "e", "Velocity-distribution errors")

    for key, label, color in (
        ("epoch_total_energy_drift", "EPOCH", EPOCH_COLOR),
        ("predicted_total_energy_drift", "Model C", MODEL_COLOR),
    ):
        x, y = _ecdf(
            100.0
            * np.abs(np.asarray([float(record[key]) for record in records]))
        )
        axes[1, 2].step(_positive(x), y, where="post", color=color, label=label)
    axes[1, 2].set_xscale("log")
    axes[1, 2].set_xlabel("absolute total-energy drift (%)")
    axes[1, 2].set_ylabel("ECDF")
    axes[1, 2].legend(fontsize=8)
    _panel_title(axes[1, 2], "f", "Energy drift")

    figure.suptitle(
        "Model C v2.1 — case-level validation distributions",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def plot_energy_overview(
    records: list[dict[str, Any]], destination: Path, *, dpi: int
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 10.0), constrained_layout=True)
    epoch_drift = np.abs(
        np.asarray([float(record["epoch_total_energy_drift"]) for record in records])
    )
    model_drift = np.abs(
        np.asarray([float(record["predicted_total_energy_drift"]) for record in records])
    )

    parity_axis = axes[0, 0]
    for record, x_value, y_value in zip(
        records, epoch_drift, model_drift, strict=True
    ):
        parity_axis.scatter(
            x_value,
            y_value,
            marker=_case_marker(record),
            s=48,
            facecolor=MODEL_COLOR if _mode_correct(record) else "white",
            edgecolor=MODEL_COLOR,
            linewidth=1.2,
        )
    lower = float(min(epoch_drift.min(), model_drift.min())) / 2.0
    upper = float(max(epoch_drift.max(), model_drift.max())) * 2.0
    reference = np.geomspace(lower, upper, 100)
    parity_axis.plot(reference, reference, color=EPOCH_COLOR, linestyle="--", label="equal drift")
    parity_axis.plot(reference, 10.0 * reference, color=FIELD_COLOR, linestyle=":", label="10× EPOCH")
    parity_axis.plot(reference, 100.0 * reference, color=ERROR_COLOR, linestyle=":", label="100× EPOCH")
    parity_axis.set_xscale("log")
    parity_axis.set_yscale("log")
    parity_axis.set_xlim(lower, upper)
    parity_axis.set_ylim(lower, upper)
    parity_axis.set_xlabel("absolute EPOCH total-energy drift")
    parity_axis.set_ylabel("absolute Model C total-energy drift")
    parity_axis.legend(fontsize=8)
    _panel_title(parity_axis, "a", "Per-case energy-drift parity")

    ratio_axis = axes[0, 1]
    ratios = model_drift / _positive(epoch_drift)
    ratio_x, ratio_y = _ecdf(ratios)
    ratio_axis.step(ratio_x, ratio_y, where="post", color=MODEL_COLOR)
    ratio_axis.axvline(ENERGY_GATE_RATIO, color=EPOCH_COLOR, linestyle="--", label="10× gate")
    ratio_axis.axvline(float(np.median(ratios)), color=ERROR_COLOR, linestyle=":", label=f"median per-case ratio {np.median(ratios):.1f}×")
    ratio_axis.set_xscale("log")
    ratio_axis.set_xlabel("Model C drift / EPOCH drift")
    ratio_axis.set_ylabel("fraction of validation cases ≤ ratio")
    ratio_axis.set_ylim(0.0, 1.02)
    ratio_axis.legend(fontsize=8)
    _panel_title(ratio_axis, "b", "Energy-drift ratio distribution")

    growth_records = [
        record
        for record in records
        if record.get("growth_rate_relative_error") is not None
        and bool(record["epoch_empirical_unstable"])
    ]
    growth_axis = axes[1, 0]
    _scatter_cases(
        growth_axis,
        growth_records,
        "growth_rate_relative_error",
        "predicted_total_energy_drift",
        x_scale=100.0,
        y_scale=100.0,
    )
    growth_axis.set_yscale("symlog", linthresh=0.1)
    growth_axis.axvline(15.0, color=EPOCH_COLOR, linestyle="--")
    growth_axis.set_xlabel("growth-rate relative error (%)")
    growth_axis.set_ylabel("signed Model C total-energy drift (%)")
    _panel_title(growth_axis, "c", "Energy drift versus growth accuracy")

    position_axis = axes[1, 1]
    _scatter_cases(
        position_axis,
        records,
        "periodic_position_mse_km2",
        "predicted_total_energy_drift",
        y_scale=100.0,
    )
    position_axis.set_xscale("log")
    position_axis.set_yscale("symlog", linthresh=0.1)
    position_axis.axvline(POSITION_GATE_KM2, color=EPOCH_COLOR, linestyle="--")
    position_axis.set_xlabel(r"periodic position MSE (km$^2$)")
    position_axis.set_ylabel("signed Model C total-energy drift (%)")
    position_axis.legend(handles=_case_legend(), fontsize=8)
    _panel_title(position_axis, "d", "Energy drift versus position accuracy")

    figure.suptitle(
        "Model C v2.1 — energy conservation at 50,000 steps",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def plot_optimization_efficiency(
    optimization_directory: Path, destination: Path, *, dpi: int
) -> None:
    selection = _read_json(optimization_directory / "selection.json")
    eager = _read_json(optimization_directory / "eager-profile.json")
    prefetch = _read_json(optimization_directory / "prefetch-profile.json")

    benchmark_order = ("eager", "eager_prefetch_1", "compiled_dynamic")
    labels = ("eager", "eager + prefetch", "compiled dynamic")
    rates = [
        float(selection["benchmarks"][name]["updates_per_second"])
        for name in benchmark_order
    ]
    statuses = [
        str(selection["benchmarks"][name]["equivalence"])
        for name in benchmark_order
    ]

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)
    colors = ("#6b7280", MODEL_COLOR, REJECTED_COLOR)
    bars = axes[0].bar(labels, rates, color=colors, width=0.65)
    bars[-1].set_hatch("///")
    for bar, rate, status in zip(bars, rates, statuses, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{rate:.3f}\n{status}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0.0, max(rates) * 1.38)
    axes[0].set_ylabel("optimizer updates per second")
    axes[0].tick_params(axis="x", rotation=12)
    _panel_title(axes[0], "a", "Measured training throughput")
    axes[0].text(
        0.02,
        0.98,
        "compiled rejected: maximum output difference 0.03125 > 0.02",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        color=REJECTED_COLOR,
        fontsize=8,
    )

    stage_keys = (
        "preparation",
        "transfer",
        "forward",
        "backward",
        "optimizer",
        "prefetch_wait",
    )
    stage_labels = (
        "example preparation",
        "host→device transfer",
        "forward",
        "backward",
        "optimizer",
        "prefetch wait",
    )
    stage_colors = (
        "#9ca3af",
        "#fbbf24",
        FIELD_COLOR,
        MODEL_COLOR,
        SECONDARY_COLOR,
        ERROR_COLOR,
    )
    profiles = (eager["median_stage_fraction"], prefetch["median_stage_fraction"])
    bottom = np.zeros(2, dtype=np.float64)
    for key, label, color in zip(
        stage_keys, stage_labels, stage_colors, strict=True
    ):
        values = np.asarray([float(profile.get(key, 0.0)) for profile in profiles])
        axes[1].bar(
            ("eager", "eager + prefetch"),
            values,
            bottom=bottom,
            label=label,
            color=color,
            width=0.58,
        )
        bottom += values
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("median fraction of update time")
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _panel_title(axes[1], "b", "Where each optimizer update spends time")

    figure.suptitle(
        "Model C v2.1 — optimization evidence",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(destination, dpi=dpi)
    plt.close(figure)


def write_compact_data(
    training: TrainingSeries,
    milestones: list[Milestone],
    records: list[dict[str, Any]],
    destination: Path,
) -> None:
    arrays: dict[str, np.ndarray] = {
        "training_step": training.step,
        "training_elapsed_s": training.elapsed_s,
        "training_learning_rate": training.learning_rate,
        "training_acceleration_loss": training.acceleration_loss,
        "training_field_loss": training.field_loss,
        "teacher_step": training.teacher_step,
        "teacher_acceleration_ratio": training.teacher_acceleration_ratio,
        "teacher_field_ratio": training.teacher_field_ratio,
        "teacher_acceleration_mse": training.teacher_acceleration_mse,
        "teacher_field_mse": training.teacher_field_mse,
        "milestone_step": np.asarray([item.step for item in milestones]),
        "case_id": np.asarray([str(record["case_id"]) for record in records]),
    }
    summary_keys = sorted(
        key
        for key, value in milestones[-1].summary.items()
        if isinstance(value, (int, float, bool))
    )
    for key in summary_keys:
        arrays[f"milestone_{key}"] = np.asarray(
            [float(item.summary[key]) for item in milestones], dtype=np.float64
        )

    record_keys = sorted(set.intersection(*(set(record) for record in records)))
    for key in record_keys:
        if key == "case_id":
            continue
        values = [record[key] for record in records]
        if all(value is None or isinstance(value, (int, float, bool)) for value in values):
            arrays[f"case_{key}"] = np.asarray(
                [np.nan if value is None else float(value) for value in values],
                dtype=np.float64,
            )

    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(destination)


def write_manifest(
    destination: Path,
    *,
    run_root: Path,
    training: TrainingSeries,
    milestones: list[Milestone],
    final_step: int,
    records: list[dict[str, Any]],
    outputs: list[Path],
) -> None:
    payload = {
        "schema_version": 1,
        "source_run_root": str(run_root),
        "training_update_count": int(len(training.step)),
        "teacher_validation_count": int(len(training.teacher_step)),
        "milestone_steps": [item.step for item in milestones],
        "final_validation_step": final_step,
        "validation_case_count": len(records),
        "outputs": [path.name for path in outputs],
        "source_artifacts": [
            "ladder-seed-250300275/training.jsonl",
            "ladder-seed-250300275/validation-step-000500.json",
            "ladder-seed-250300275/validation-step-002000.json",
            "ladder-seed-250300275/validation-step-010000.json",
            "ladder-seed-250300275/validation-step-050000.json",
            "optimization/selection.json",
            "optimization/eager-profile.json",
            "optimization/prefetch-profile.json",
        ],
    }
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def generate_phase1(
    run_root: Path,
    output_directory: Path,
    *,
    dpi: int = 180,
    smoothing_window: int = 501,
) -> list[Path]:
    ladder_directory = run_root / "ladder-seed-250300275"
    training = load_training_series(ladder_directory / "training.jsonl")
    milestones = load_milestones(ladder_directory)
    final_step, records = load_final_records(ladder_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    outputs = [
        output_directory / "phase1-data.npz",
        output_directory / "training-dynamics.png",
        output_directory / "validation-overview.png",
        output_directory / "validation-distributions.png",
        output_directory / "energy-overview.png",
        output_directory / "optimization-efficiency.png",
    ]
    write_compact_data(training, milestones, records, outputs[0])
    plot_training_dynamics(
        training,
        milestones,
        outputs[1],
        dpi=dpi,
        smoothing_window=smoothing_window,
    )
    plot_validation_overview(records, outputs[2], dpi=dpi)
    plot_validation_distributions(records, outputs[3], dpi=dpi)
    plot_energy_overview(records, outputs[4], dpi=dpi)
    plot_optimization_efficiency(run_root / "optimization", outputs[5], dpi=dpi)

    manifest = output_directory / "manifest.json"
    write_manifest(
        manifest,
        run_root=run_root,
        training=training,
        milestones=milestones,
        final_step=final_step,
        records=records,
        outputs=outputs,
    )
    outputs.append(manifest)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", type=Path, default=Path("runs/v2.1")
    )
    parser.add_argument(
        "--output-directory", type=Path, default=Path("figures/phase1")
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--smoothing-window", type=int, default=501)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    if args.smoothing_window < 1:
        parser.error("--smoothing-window must be positive")
    for output in generate_phase1(
        args.run_root,
        args.output_directory,
        dpi=args.dpi,
        smoothing_window=args.smoothing_window,
    ):
        print(output)


if __name__ == "__main__":
    main()
