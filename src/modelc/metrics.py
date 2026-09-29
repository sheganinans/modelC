"""Physics-facing metrics for EPOCH and learned rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.constants import electron_mass, epsilon_0
from scipy.stats import wasserstein_distance

from modelc.dataset.periodic import minimum_image_displacement
from modelc.dataset.schema import Trajectory
from modelc.pic.diagnostics import fit_growth_interval, fourier_amplitudes
from modelc.rollout import Rollout
from modelc.theory.dispersion import (
    beam_plasma_frequency,
    discrete_mode_growth,
    drift_velocity,
    fastest_discrete_mode,
    thermal_velocity,
)


@dataclass(frozen=True, slots=True)
class RolloutMetrics:
    case_id: str
    finite: bool
    periodic_position_mse_km2: float
    velocity_rmse_m_s: float
    final_velocity_wasserstein_m_s: float
    density_nrmse: float
    electric_field_nrmse: float
    translation_aligned_field_nrmse: float
    field_spectrum_nrmse: float
    density_spectrum_nrmse: float
    theoretical_mode: int
    theoretical_growth_rate_s_inv: float
    epoch_fitted_mode: int
    epoch_growth_rate_s_inv: float
    predicted_growth_rate_s_inv: float
    growth_rate_relative_error: float
    epoch_growth_standard_error_s_inv: float
    predicted_growth_standard_error_s_inv: float
    epoch_fit_r_squared: float
    predicted_fit_r_squared: float
    epoch_empirical_unstable: bool
    predicted_empirical_unstable: bool
    epoch_dominant_mode: int
    predicted_dominant_mode: int
    epoch_saturation_time_s: float
    predicted_saturation_time_s: float
    particle_energy_relative_error_final: float
    field_energy_relative_error_final: float
    epoch_total_energy_drift: float
    predicted_total_energy_drift: float

    def to_dict(self) -> dict[str, str | float | bool | int]:
        return asdict(self)


def deposit_density(
    wrapped_positions_m: np.ndarray,
    weights: np.ndarray,
    box_length_m: float,
    bins: int = 400,
) -> np.ndarray:
    density = np.empty((len(wrapped_positions_m), bins), dtype=np.float64)
    cell_width = box_length_m / bins
    for index, positions in enumerate(wrapped_positions_m):
        density[index] = np.histogram(
            positions, bins=bins, range=(0.0, box_length_m), weights=weights
        )[0] / cell_width
    return density


def _nrmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    denominator = float(np.std(truth))
    if denominator == 0.0:
        denominator = float(np.sqrt(np.mean(truth**2)))
    return float(np.sqrt(np.mean((prediction - truth) ** 2)) / denominator)


def _fit_exact_interval(
    times: np.ndarray, amplitude: np.ndarray, start: int, stop: int
) -> tuple[float, float, float, float]:
    x = times[start:stop]
    y = np.log(np.maximum(amplitude[start:stop], np.finfo(np.float64).tiny))
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual = float(np.sum((y - fitted) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - residual / total if total > 0.0 else 0.0
    ratio = float(amplitude[stop - 1] / amplitude[start])
    centered_time = float(np.sum((x - x.mean()) ** 2))
    if len(x) > 2 and centered_time > 0.0:
        standard_error = float(
            np.sqrt((residual / (len(x) - 2)) / centered_time)
        )
    else:
        standard_error = float("nan")
    return float(slope), r_squared, ratio, standard_error


def _translation_aligned_nrmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    aligned = np.empty_like(prediction)
    for index, (predicted_row, truth_row) in enumerate(
        zip(prediction, truth, strict=True)
    ):
        correlation = np.fft.irfft(
            np.fft.rfft(truth_row) * np.conj(np.fft.rfft(predicted_row)),
            n=len(truth_row),
        )
        shift = int(np.argmax(correlation))
        aligned[index] = np.roll(predicted_row, shift)
    return _nrmse(aligned, truth)


def evaluate_rollout(trajectory: Trajectory, prediction: Rollout) -> RolloutMetrics:
    """Evaluate one complete rollout using one EPOCH-selected growth window."""

    predicted_segment = slice(8, None)
    periodic_error = minimum_image_displacement(
        prediction.wrapped_positions_m[predicted_segment]
        - trajectory.wrapped_positions_m[predicted_segment],
        trajectory.box_length_m,
    )
    truth_velocity = np.diff(trajectory.unwrapped_positions_m, axis=0) / np.diff(
        trajectory.times_s
    )[:, None]
    predicted_velocity = np.diff(prediction.unwrapped_positions_m, axis=0) / np.diff(
        trajectory.times_s
    )[:, None]
    predicted_density = deposit_density(
        prediction.wrapped_positions_m,
        trajectory.particle_weight,
        trajectory.box_length_m,
    )
    truth_field = trajectory.electric_field_v_m[predicted_segment]
    predicted_field = prediction.electric_field_v_m[predicted_segment]
    truth_modes = fourier_amplitudes(trajectory.electric_field_v_m)
    predicted_modes = fourier_amplitudes(prediction.electric_field_v_m)
    theory = discrete_mode_growth(
        box_length_m=trajectory.box_length_m,
        maximum_mode=30,
        drift_velocity_m_s=drift_velocity(trajectory.drift_momentum_kg_m_s),
        thermal_velocity_m_s=thermal_velocity(trajectory.temperature_K),
        beam_plasma_frequency_s_inv=beam_plasma_frequency(
            trajectory.beam_density_m_inv
        ),
    )
    theoretical = fastest_discrete_mode(theory)
    if theoretical.growth_rate_s_inv > 0.0:
        fitted_mode = theoretical.mode
    else:
        fitted_mode = int(np.argmax(np.max(truth_modes[:, 1:31], axis=0)) + 1)
    epoch_fit = fit_growth_interval(
        trajectory.times_s, truth_modes[:, fitted_mode], mode=fitted_mode
    )
    predicted_growth, predicted_r2, predicted_ratio, predicted_growth_error = (
        _fit_exact_interval(
            trajectory.times_s,
            predicted_modes[:, fitted_mode],
            epoch_fit.start_index,
            epoch_fit.stop_index,
        )
    )
    truth_density_modes = np.abs(np.fft.rfft(trajectory.electron_density_m_inv, axis=1))
    predicted_density_modes = np.abs(np.fft.rfft(predicted_density, axis=1))
    epoch_unstable = bool(
        epoch_fit.growth_rate_s_inv > 0.0
        and epoch_fit.r_squared >= 0.97
        and epoch_fit.amplitude_ratio >= 5.0
        and epoch_fit.growth_rate_s_inv > 2.0 * epoch_fit.standard_error_s_inv
    )
    predicted_unstable = bool(
        predicted_growth > 0.0 and predicted_r2 >= 0.97 and predicted_ratio >= 5.0
    )
    if epoch_fit.growth_rate_s_inv != 0.0:
        relative_growth_error = abs(
            predicted_growth - epoch_fit.growth_rate_s_inv
        ) / abs(epoch_fit.growth_rate_s_inv)
    else:
        relative_growth_error = float("nan")
    truth_particle_energy = 0.5 * electron_mass * np.sum(
        trajectory.particle_weight[None, :] * truth_velocity**2, axis=1
    )
    predicted_particle_energy = 0.5 * electron_mass * np.sum(
        trajectory.particle_weight[None, :] * predicted_velocity**2, axis=1
    )
    truth_field_energy = (
        0.5
        * epsilon_0
        * trajectory.box_length_m
        * np.mean(trajectory.electric_field_v_m**2, axis=1)
    )
    predicted_field_energy = (
        0.5
        * epsilon_0
        * trajectory.box_length_m
        * np.mean(prediction.electric_field_v_m**2, axis=1)
    )
    truth_total = truth_particle_energy + truth_field_energy[1:]
    predicted_total = predicted_particle_energy + predicted_field_energy[1:]
    fit_window = slice(epoch_fit.start_index, epoch_fit.stop_index)
    epoch_dominant = int(
        np.argmax(np.max(truth_modes[fit_window, 1:31], axis=0)) + 1
    )
    predicted_dominant = int(
        np.argmax(np.max(predicted_modes[fit_window, 1:31], axis=0)) + 1
    )
    return RolloutMetrics(
        case_id=trajectory.case_id,
        finite=bool(
            np.all(np.isfinite(prediction.unwrapped_positions_m))
            and np.all(np.isfinite(prediction.electric_field_v_m))
        ),
        periodic_position_mse_km2=float(np.mean((periodic_error / 1000.0) ** 2)),
        velocity_rmse_m_s=float(
            np.sqrt(np.mean((predicted_velocity[7:] - truth_velocity[7:]) ** 2))
        ),
        final_velocity_wasserstein_m_s=float(
            wasserstein_distance(predicted_velocity[-1], truth_velocity[-1])
        ),
        density_nrmse=_nrmse(
            predicted_density[predicted_segment],
            trajectory.electron_density_m_inv[predicted_segment],
        ),
        electric_field_nrmse=_nrmse(predicted_field, truth_field),
        translation_aligned_field_nrmse=_translation_aligned_nrmse(
            predicted_field, truth_field
        ),
        field_spectrum_nrmse=_nrmse(
            predicted_modes[predicted_segment, 1:31],
            truth_modes[predicted_segment, 1:31],
        ),
        density_spectrum_nrmse=_nrmse(
            predicted_density_modes[predicted_segment, 1:31],
            truth_density_modes[predicted_segment, 1:31],
        ),
        theoretical_mode=theoretical.mode,
        theoretical_growth_rate_s_inv=theoretical.growth_rate_s_inv,
        epoch_fitted_mode=fitted_mode,
        epoch_growth_rate_s_inv=epoch_fit.growth_rate_s_inv,
        predicted_growth_rate_s_inv=predicted_growth,
        growth_rate_relative_error=relative_growth_error,
        epoch_growth_standard_error_s_inv=epoch_fit.standard_error_s_inv,
        predicted_growth_standard_error_s_inv=predicted_growth_error,
        epoch_fit_r_squared=epoch_fit.r_squared,
        predicted_fit_r_squared=predicted_r2,
        epoch_empirical_unstable=epoch_unstable,
        predicted_empirical_unstable=predicted_unstable,
        epoch_dominant_mode=epoch_dominant,
        predicted_dominant_mode=predicted_dominant,
        epoch_saturation_time_s=float(
            trajectory.times_s[np.argmax(truth_modes[:, fitted_mode])]
        ),
        predicted_saturation_time_s=float(
            trajectory.times_s[np.argmax(predicted_modes[:, fitted_mode])]
        ),
        particle_energy_relative_error_final=float(
            abs(predicted_particle_energy[-1] - truth_particle_energy[-1])
            / truth_particle_energy[-1]
        ),
        field_energy_relative_error_final=float(
            abs(predicted_field_energy[-1] - truth_field_energy[-1])
            / max(truth_field_energy[-1], np.finfo(float).tiny)
        ),
        epoch_total_energy_drift=float(
            (truth_total[-1] - truth_total[6]) / truth_total[6]
        ),
        predicted_total_energy_drift=float(
            (predicted_total[-1] - predicted_total[6]) / predicted_total[6]
        ),
    )
