"""Dispersion relations for equal, counterpropagating electron beams.

The thermal velocity convention is the one-dimensional Gaussian standard
 deviation, ``sqrt(k_B T / m_e)``, matching arXiv:2503.00274. Each beam's
number density is passed separately; consequently ``omega_pb`` is the plasma
frequency of one beam, not of the combined electron population.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.constants import Boltzmann, electron_mass, elementary_charge, epsilon_0
from scipy.optimize import brentq
from scipy.special import wofz


@dataclass(frozen=True, slots=True)
class ModeGrowth:
    """Growth rate for one spatial Fourier mode."""

    mode: int
    wavenumber_m_inv: float
    growth_rate_s_inv: float


def beam_plasma_frequency(number_density_m_inv: float) -> float:
    """Return the one-beam plasma frequency in rad/s.

    In the paper's one-dimensional setup the supplied linear number density is
    used in the usual plasma-frequency expression, as done by EPOCH for the
    corresponding 1D species density.
    """

    if number_density_m_inv <= 0:
        raise ValueError("beam number density must be positive")
    return sqrt(
        number_density_m_inv * elementary_charge**2 / (epsilon_0 * electron_mass)
    )


def thermal_velocity(temperature_K: float) -> float:
    """Return the standard deviation of the 1D Maxwellian velocity in m/s."""

    if temperature_K < 0:
        raise ValueError("temperature cannot be negative")
    return sqrt(Boltzmann * temperature_K / electron_mass)


def drift_velocity(momentum_kg_m_s: float) -> float:
    """Convert drift momentum to the nonrelativistic velocity used by the paper."""

    if momentum_kg_m_s < 0:
        raise ValueError("drift momentum magnitude cannot be negative")
    return momentum_kg_m_s / electron_mass


def cold_growth_rate(
    wavenumber_m_inv: float,
    drift_velocity_m_s: float,
    beam_plasma_frequency_s_inv: float,
) -> float:
    """Return the unstable cold-beam growth rate for one wavenumber.

    Stable modes return zero. The symmetric cold two-stream solution is

    ``gamma/wp = sqrt(sqrt(1 + 4 h^2) - h^2 - 1)``,

    where ``h = k v0 / wp``.
    """

    if wavenumber_m_inv <= 0:
        raise ValueError("wavenumber must be positive")
    if drift_velocity_m_s <= 0:
        raise ValueError("drift velocity must be positive")
    if beam_plasma_frequency_s_inv <= 0:
        raise ValueError("plasma frequency must be positive")

    h = wavenumber_m_inv * drift_velocity_m_s / beam_plasma_frequency_s_inv
    radicand = sqrt(1.0 + 4.0 * h * h) - h * h - 1.0
    if radicand <= 0.0:
        return 0.0
    return beam_plasma_frequency_s_inv * sqrt(radicand)


def _one_plus_zeta_z(zeta: complex) -> complex:
    """Evaluate ``1 + zeta Z(zeta)`` without large-z cancellation."""

    if abs(zeta) <= 12.0:
        plasma_z = 1j * sqrt(pi) * wofz(zeta)
        return 1.0 + zeta * plasma_z

    inv_z2 = 1.0 / (zeta * zeta)
    return -0.5 * inv_z2 * (
        1.0
        + 1.5 * inv_z2
        + 3.75 * inv_z2**2
        + 13.125 * inv_z2**3
        + 59.0625 * inv_z2**4
    )


def warm_dielectric(
    omega_s_inv: complex,
    wavenumber_m_inv: float,
    drift_velocity_m_s: float,
    thermal_velocity_m_s: float,
    beam_plasma_frequency_s_inv: float,
) -> complex:
    """Return the electrostatic dielectric function for two Gaussian beams."""

    if wavenumber_m_inv <= 0:
        raise ValueError("wavenumber must be positive")
    if drift_velocity_m_s <= 0:
        raise ValueError("drift velocity must be positive")
    if thermal_velocity_m_s <= 0:
        raise ValueError("thermal velocity must be positive")
    if beam_plasma_frequency_s_inv <= 0:
        raise ValueError("plasma frequency must be positive")

    coefficient = beam_plasma_frequency_s_inv**2 / (
        wavenumber_m_inv**2 * thermal_velocity_m_s**2
    )
    susceptibility = 0.0j
    for beam_velocity in (-drift_velocity_m_s, drift_velocity_m_s):
        zeta = (
            omega_s_inv / wavenumber_m_inv - beam_velocity
        ) / (sqrt(2.0) * thermal_velocity_m_s)
        susceptibility += coefficient * _one_plus_zeta_z(zeta)
    return 1.0 + susceptibility


def warm_growth_rate(
    wavenumber_m_inv: float,
    drift_velocity_m_s: float,
    thermal_velocity_m_s: float,
    beam_plasma_frequency_s_inv: float,
    *,
    scan_points: int = 4096,
) -> float:
    """Return the positive purely imaginary root for symmetric Gaussian beams.

    Stable modes return zero. Symmetry makes the unstable branch purely
    imaginary, so the complex dispersion relation can be solved robustly as a
    one-dimensional root in ``gamma`` for ``omega = i gamma``.
    """

    if thermal_velocity_m_s == 0.0:
        return cold_growth_rate(
            wavenumber_m_inv,
            drift_velocity_m_s,
            beam_plasma_frequency_s_inv,
        )
    if scan_points < 32:
        raise ValueError("scan_points must be at least 32")

    def residual(gamma: float) -> float:
        dielectric = warm_dielectric(
            1j * gamma,
            wavenumber_m_inv,
            drift_velocity_m_s,
            thermal_velocity_m_s,
            beam_plasma_frequency_s_inv,
        )
        imaginary_tolerance = 1e-8 * max(1.0, abs(dielectric.real))
        if abs(dielectric.imag) > imaginary_tolerance:
            raise ArithmeticError(
                "symmetric warm-beam dielectric unexpectedly has a material "
                f"imaginary component: {dielectric.imag}"
            )
        return float(dielectric.real)

    wp = beam_plasma_frequency_s_inv
    positive_grid = np.geomspace(wp * 1e-10, wp * 2.0, scan_points)
    gamma_grid = np.concatenate(([0.0], positive_grid))
    residuals = np.asarray([residual(float(gamma)) for gamma in gamma_grid])

    roots: list[float] = []
    for left, right, f_left, f_right in zip(
        gamma_grid[:-1], gamma_grid[1:], residuals[:-1], residuals[1:], strict=True
    ):
        if not np.isfinite(f_left) or not np.isfinite(f_right):
            continue
        if f_left == 0.0 and left > 0.0:
            roots.append(float(left))
        elif f_left * f_right < 0.0:
            roots.append(
                float(brentq(residual, float(left), float(right), xtol=wp * 1e-13))
            )

    return max(roots, default=0.0)


def discrete_mode_growth(
    *,
    box_length_m: float,
    maximum_mode: int,
    drift_velocity_m_s: float,
    beam_plasma_frequency_s_inv: float,
    thermal_velocity_m_s: float = 0.0,
) -> tuple[ModeGrowth, ...]:
    """Calculate growth rates for the positive modes of a periodic box."""

    if box_length_m <= 0:
        raise ValueError("box length must be positive")
    if maximum_mode < 1:
        raise ValueError("maximum_mode must be positive")

    results: list[ModeGrowth] = []
    for mode in range(1, maximum_mode + 1):
        wavenumber = 2.0 * pi * mode / box_length_m
        if thermal_velocity_m_s == 0.0:
            growth_rate = cold_growth_rate(
                wavenumber, drift_velocity_m_s, beam_plasma_frequency_s_inv
            )
        else:
            growth_rate = warm_growth_rate(
                wavenumber,
                drift_velocity_m_s,
                thermal_velocity_m_s,
                beam_plasma_frequency_s_inv,
            )
        results.append(ModeGrowth(mode, wavenumber, growth_rate))
    return tuple(results)


def fastest_discrete_mode(modes: tuple[ModeGrowth, ...]) -> ModeGrowth:
    """Return the fastest mode, preferring the lower mode on an exact tie."""

    if not modes:
        raise ValueError("at least one mode is required")
    return max(modes, key=lambda item: (item.growth_rate_s_inv, -item.mode))
