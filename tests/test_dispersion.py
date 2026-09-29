from __future__ import annotations

from math import isclose, pi, sqrt

from modelc.theory.dispersion import (
    beam_plasma_frequency,
    cold_growth_rate,
    discrete_mode_growth,
    drift_velocity,
    fastest_discrete_mode,
    thermal_velocity,
    warm_growth_rate,
)


def test_cold_continuous_maximum() -> None:
    omega_pb = 300.0
    velocity_0 = 4.0e6
    wavenumber = sqrt(3.0) * omega_pb / (2.0 * velocity_0)

    gamma = cold_growth_rate(wavenumber, velocity_0, omega_pb)

    assert isclose(gamma, omega_pb / 2.0, rel_tol=1e-14)


def test_paper_example_selects_fifth_discrete_mode() -> None:
    omega_pb = beam_plasma_frequency(25.0)
    velocity_0 = drift_velocity(3.5e-24)
    modes = discrete_mode_growth(
        box_length_m=500_000.0,
        maximum_mode=200,
        drift_velocity_m_s=velocity_0,
        beam_plasma_frequency_s_inv=omega_pb,
    )

    fastest = fastest_discrete_mode(modes)

    assert fastest.mode == 5
    assert isclose(fastest.wavenumber_m_inv, 2.0 * pi * 5 / 500_000.0)
    assert isclose(fastest.growth_rate_s_inv, omega_pb / 2.0, rel_tol=2e-4)


def test_warm_solution_converges_to_cold_solution() -> None:
    omega_pb = beam_plasma_frequency(25.0)
    velocity_0 = drift_velocity(3.5e-24)
    wavenumber = 2.0 * pi * 5 / 500_000.0
    cold = cold_growth_rate(wavenumber, velocity_0, omega_pb)

    warm = warm_growth_rate(
        wavenumber,
        velocity_0,
        velocity_0 * 1e-3,
        omega_pb,
        scan_points=1024,
    )

    assert isclose(warm, cold, rel_tol=2e-5)


def test_warm_reference_case_is_unstable_but_slower_than_cold() -> None:
    omega_pb = beam_plasma_frequency(25.0)
    velocity_0 = drift_velocity(3.5e-24)
    velocity_th = thermal_velocity(20_000.0)
    wavenumber = 2.0 * pi * 5 / 500_000.0

    warm = warm_growth_rate(
        wavenumber, velocity_0, velocity_th, omega_pb, scan_points=1024
    )
    cold = cold_growth_rate(wavenumber, velocity_0, omega_pb)

    assert 0.0 < warm < cold


def test_paper_warm_case_has_no_unstable_mode() -> None:
    omega_pb = beam_plasma_frequency(19.0)
    velocity_0 = drift_velocity(1.3853422017532118e-24)
    velocity_th = thermal_velocity(94_518.82186652969)
    modes = discrete_mode_growth(
        box_length_m=500_000.0,
        maximum_mode=30,
        drift_velocity_m_s=velocity_0,
        thermal_velocity_m_s=velocity_th,
        beam_plasma_frequency_s_inv=omega_pb,
    )

    assert all(mode.growth_rate_s_inv == 0.0 for mode in modes)
