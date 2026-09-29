from __future__ import annotations

import numpy as np

from modelc.pic.diagnostics import fit_growth_interval, fourier_amplitudes


def test_fourier_amplitude_recovers_spatial_mode() -> None:
    grid = np.arange(400, dtype=np.float64)
    values = 3.25 * np.cos(2.0 * np.pi * 7.0 * grid / 400.0)[None, :]
    amplitudes = fourier_amplitudes(values)
    assert np.isclose(amplitudes[0, 7], 3.25, rtol=1e-12)
    assert np.max(np.delete(amplitudes[0], 7)) < 1e-12


def test_growth_fit_recovers_sustained_exponential() -> None:
    times = np.linspace(0.0, 0.060, 401)
    amplitudes = 1.0e-8 * np.exp(120.0 * times)
    fit = fit_growth_interval(times, amplitudes, mode=4)
    assert fit.mode == 4
    assert fit.amplitude_ratio >= 5.0
    assert fit.stop_time_s - fit.start_time_s >= 0.015
    assert np.isclose(fit.growth_rate_s_inv, 120.0, rtol=1e-9)
    assert fit.r_squared > 1.0 - 1e-12


def test_growth_fit_rejects_shape_mismatch() -> None:
    with np.testing.assert_raises(ValueError):
        fit_growth_interval(np.arange(10.0), np.arange(9.0), mode=1)
