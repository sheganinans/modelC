from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, epsilon_0

from modelc.dataset.graph import periodic_radius_graph
from modelc.diagnostics_v2 import (
    charge_neutrality_relative_error,
    gauss_law_relative_residual,
)
from modelc.metrics import deposit_density


def test_density_deposition_preserves_uniform_charge() -> None:
    box_length = 8.0
    positions = (np.arange(8, dtype=np.float64) + 0.5)[None, :]
    density = deposit_density(
        positions,
        np.ones(8, dtype=np.float64),
        box_length,
        bins=8,
    )
    np.testing.assert_allclose(density, 1.0)
    np.testing.assert_allclose(charge_neutrality_relative_error(density, 1.0), 0.0)


def test_spectral_gauss_residual_accepts_consistent_sinusoid() -> None:
    cells = 64
    box_length = 8.0
    grid = np.arange(cells, dtype=np.float64) * box_length / cells
    mode = 3
    wavenumber = 2.0 * np.pi * mode / box_length
    ion_density = 12.0
    amplitude = 2.5
    density = ion_density + amplitude * np.cos(wavenumber * grid)
    field = (
        -elementary_charge
        * amplitude
        / (epsilon_0 * wavenumber)
        * np.sin(wavenumber * grid)
    )
    residual = gauss_law_relative_residual(
        field[None, :],
        density[None, :],
        ion_density_m_inv=ion_density,
        box_length_m=box_length,
    )
    assert residual[0] < 1.0e-12


def test_periodic_graph_is_translation_equivariant() -> None:
    positions = np.asarray([0.1, 0.4, 2.0, 7.9, 9.7])
    shifted = np.mod(positions + 2.3, 10.0)
    reference = periodic_radius_graph(
        positions,
        box_length_m=10.0,
        radius_m=1.0,
        maximum_neighbors=8,
    )
    translated = periodic_radius_graph(
        shifted,
        box_length_m=10.0,
        radius_m=1.0,
        maximum_neighbors=8,
    )
    np.testing.assert_array_equal(translated.edge_index, reference.edge_index)
    np.testing.assert_allclose(
        translated.edge_features,
        reference.edge_features,
        atol=1.0e-6,
    )
