"""Fourier and growth-rate diagnostics for one-dimensional EPOCH runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from modelc.theory.dispersion import (
    beam_plasma_frequency,
    discrete_mode_growth,
    drift_velocity,
    fastest_discrete_mode,
    thermal_velocity,
)

@dataclass(frozen=True, slots=True)
class FieldTrajectory:
    """Field and gridded-density history consumed by the diagnostics."""

    times_s: np.ndarray
    electric_field_v_m: np.ndarray
    electron_density_m_inv: np.ndarray
    x_grid_m: np.ndarray
    steps: np.ndarray
    source_files: tuple[Path, ...]



@dataclass(frozen=True, slots=True)
class GrowthFit:
    """Log-linear least-squares fit to a Fourier amplitude."""

    mode: int
    start_index: int
    stop_index: int
    start_time_s: float
    stop_time_s: float
    growth_rate_s_inv: float
    standard_error_s_inv: float
    r_squared: float
    amplitude_ratio: float


@dataclass(frozen=True, slots=True)
class DiagnosticResult:
    """Machine-readable physics summary of an EPOCH trajectory."""

    snapshots: int
    grid_points: int
    first_time_s: float
    last_time_s: float
    median_output_interval_s: float
    minimum_pic_step_interval: int
    maximum_pic_step_interval: int
    theoretical_fastest_mode: int
    theoretical_growth_rate_s_inv: float
    fitted_mode: int
    fitted_growth_rate_s_inv: float
    fitted_growth_standard_error_s_inv: float
    fitted_r_squared: float
    fitted_amplitude_ratio: float
    fit_start_time_s: float
    fit_stop_time_s: float
    empirical_unstable: bool
    dominant_mode_at_peak: int
    peak_electric_field_v_m: float

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def fourier_amplitudes(values: np.ndarray) -> np.ndarray:
    """Return one-sided spatial Fourier amplitudes for every time row."""

    if values.ndim != 2:
        raise ValueError("expected a time-by-grid array")
    amplitudes = 2.0 * np.abs(np.fft.rfft(values, axis=1)) / values.shape[1]
    amplitudes[:, 0] *= 0.5
    if values.shape[1] % 2 == 0:
        amplitudes[:, -1] *= 0.5
    return amplitudes

def _regression_prefixes(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def prefix(values: np.ndarray) -> np.ndarray:
        return np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(values)))

    return prefix(x), prefix(y), prefix(x * x), prefix(y * y), prefix(x * y)


def _linear_regression(
    prefixes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    start: int,
    stop: int,
) -> tuple[float, float, float]:
    """Return slope, slope standard error, and R² for one half-open slice."""

    count = stop - start
    sums = [float(values[stop] - values[start]) for values in prefixes]
    sum_x, sum_y, sum_xx, sum_yy, sum_xy = sums
    centered_xx = sum_xx - sum_x * sum_x / count
    centered_yy = sum_yy - sum_y * sum_y / count
    centered_xy = sum_xy - sum_x * sum_y / count
    if count <= 2 or centered_xx <= 0.0 or centered_yy <= 0.0:
        return 0.0, float("inf"), 0.0
    slope = centered_xy / centered_xx
    r_squared = min(1.0, max(0.0, centered_xy**2 / (centered_xx * centered_yy)))
    residual_sum_squares = max(0.0, centered_yy * (1.0 - r_squared))
    standard_error = sqrt(residual_sum_squares / (count - 2) / centered_xx)
    return slope, standard_error, r_squared


def fit_growth_interval(
    times_s: np.ndarray,
    amplitudes: np.ndarray,
    *,
    mode: int,
    minimum_duration_s: float = 15.0e-3,
    maximum_duration_s: float = 30.0e-3,
) -> GrowthFit:
    """Select a sustained log-linear growth interval without using theory.

    Candidate windows must grow by at least a factor of five and end before the
    last 30% of the mode's peak amplitude. The highest-R² window wins; duration
    and dynamic range break effectively exact ties.
    """

    if times_s.ndim != 1 or amplitudes.shape != times_s.shape:
        raise ValueError("times and amplitudes must be equal-length vectors")
    if len(times_s) < 8:
        raise ValueError("at least eight snapshots are required")
    positive = np.maximum(amplitudes, np.finfo(np.float64).tiny)
    log_amplitude = np.log(positive)
    prefixes = _regression_prefixes(times_s, log_amplitude)
    dt = float(np.median(np.diff(times_s)))
    minimum_points = max(8, int(np.ceil(minimum_duration_s / dt)) + 1)
    maximum_points = max(minimum_points, int(np.floor(maximum_duration_s / dt)) + 1)
    peak = float(np.max(positive))
    candidates: list[GrowthFit] = []

    for start in range(0, len(times_s) - minimum_points + 1):
        largest_stop = min(len(times_s), start + maximum_points)
        for stop in range(start + minimum_points, largest_stop + 1):
            segment = positive[start:stop]
            ratio = float(segment[-1] / segment[0])
            if ratio < 5.0 or float(segment[-1]) > 0.70 * peak:
                continue
            slope, standard_error, r_squared = _linear_regression(
                prefixes, start, stop
            )
            if slope <= 0.0 or not np.isfinite(standard_error):
                continue
            candidates.append(
                GrowthFit(
                    mode=mode,
                    start_index=start,
                    stop_index=stop,
                    start_time_s=float(times_s[start]),
                    stop_time_s=float(times_s[stop - 1]),
                    growth_rate_s_inv=slope,
                    standard_error_s_inv=standard_error,
                    r_squared=r_squared,
                    amplitude_ratio=ratio,
                )
            )

    if not candidates:
        slope, standard_error, r_squared = _linear_regression(
            prefixes, 0, len(times_s)
        )
        return GrowthFit(
            mode,
            0,
            len(times_s),
            float(times_s[0]),
            float(times_s[-1]),
            slope,
            standard_error,
            r_squared,
            float(positive[-1] / positive[0]),
        )
    return max(
        candidates,
        key=lambda fit: (
            fit.r_squared,
            fit.stop_time_s - fit.start_time_s,
            fit.amplitude_ratio,
            -fit.start_index,
        ),
    )


def diagnose(
    trajectory: FieldTrajectory,
    *,
    temperature_K: float,
    drift_momentum_kg_m_s: float,
    beam_density_m_inv: float,
    box_length_m: float,
    maximum_mode: int = 30,
) -> tuple[DiagnosticResult, GrowthFit, np.ndarray, np.ndarray]:
    """Compare one EPOCH trajectory with the warm two-stream prediction."""

    field_modes = fourier_amplitudes(trajectory.electric_field_v_m)
    density_modes = fourier_amplitudes(trajectory.electron_density_m_inv)
    if maximum_mode >= field_modes.shape[1]:
        raise ValueError("maximum mode exceeds the grid Nyquist mode")
    theory = discrete_mode_growth(
        box_length_m=box_length_m,
        maximum_mode=maximum_mode,
        drift_velocity_m_s=drift_velocity(drift_momentum_kg_m_s),
        thermal_velocity_m_s=thermal_velocity(temperature_K),
        beam_plasma_frequency_s_inv=beam_plasma_frequency(beam_density_m_inv),
    )
    fastest = fastest_discrete_mode(theory)
    if fastest.growth_rate_s_inv > 0.0:
        fitted_mode = fastest.mode
        fit = fit_growth_interval(
            trajectory.times_s, field_modes[:, fitted_mode], mode=fitted_mode
        )
    else:
        fits = [
            fit_growth_interval(trajectory.times_s, field_modes[:, mode], mode=mode)
            for mode in range(1, maximum_mode + 1)
        ]
        fit = max(
            fits,
            key=lambda candidate: (
                candidate.r_squared >= 0.97,
                candidate.amplitude_ratio,
                candidate.r_squared,
            ),
        )
        fitted_mode = fit.mode

    empirical_unstable = bool(
        fit.growth_rate_s_inv > 0.0
        and fit.r_squared >= 0.97
        and fit.amplitude_ratio >= 5.0
        and fit.growth_rate_s_inv > 2.0 * fit.standard_error_s_inv
    )
    mode_peak = np.max(field_modes[:, 1 : maximum_mode + 1], axis=0)
    dominant_mode = int(np.argmax(mode_peak) + 1)
    step_intervals = np.diff(trajectory.steps)
    result = DiagnosticResult(
        snapshots=len(trajectory.times_s),
        grid_points=trajectory.electric_field_v_m.shape[1],
        first_time_s=float(trajectory.times_s[0]),
        last_time_s=float(trajectory.times_s[-1]),
        median_output_interval_s=float(np.median(np.diff(trajectory.times_s))),
        minimum_pic_step_interval=int(np.min(step_intervals)),
        maximum_pic_step_interval=int(np.max(step_intervals)),
        theoretical_fastest_mode=fastest.mode,
        theoretical_growth_rate_s_inv=fastest.growth_rate_s_inv,
        fitted_mode=fitted_mode,
        fitted_growth_rate_s_inv=fit.growth_rate_s_inv,
        fitted_growth_standard_error_s_inv=fit.standard_error_s_inv,
        fitted_r_squared=fit.r_squared,
        fitted_amplitude_ratio=fit.amplitude_ratio,
        fit_start_time_s=fit.start_time_s,
        fit_stop_time_s=fit.stop_time_s,
        empirical_unstable=empirical_unstable,
        dominant_mode_at_peak=dominant_mode,
        peak_electric_field_v_m=float(np.max(np.abs(trajectory.electric_field_v_m))),
    )
    return result, fit, field_modes, density_modes


def electric_field_energy(field_v_m: np.ndarray, box_length_m: float) -> np.ndarray:
    """Return electrostatic field energy per unit transverse area in joules/m²."""

    from scipy.constants import epsilon_0

    if field_v_m.ndim != 2 or box_length_m <= 0.0:
        raise ValueError("field must be two-dimensional and box length positive")
    return 0.5 * epsilon_0 * box_length_m * np.mean(field_v_m**2, axis=1)
