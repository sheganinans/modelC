from __future__ import annotations

import numpy as np

from modelc.dataset.graph import periodic_radius_graph
from modelc.dataset.periodic import (
    minimum_image_displacement,
    unwrap_positions,
    wrap_positions,
)


def test_minimum_image_and_unwrap_cross_periodic_boundary() -> None:
    wrapped = np.asarray([[9.8], [0.1], [0.4], [9.9]])
    unwrapped = unwrap_positions(wrapped, 10.0)
    np.testing.assert_allclose(unwrapped[:, 0], [9.8, 10.1, 10.4, 9.9])
    np.testing.assert_allclose(wrap_positions(unwrapped, 10.0), wrapped)
    np.testing.assert_allclose(
        minimum_image_displacement(np.asarray([9.7, -9.7]), 10.0), [-0.3, 0.3]
    )


def test_radius_graph_connects_across_boundary_and_includes_self() -> None:
    graph = periodic_radius_graph(
        np.asarray([0.1, 9.9, 5.0]),
        box_length_m=10.0,
        radius_m=0.5,
        maximum_neighbors=8,
    )
    edges = set(map(tuple, graph.edge_index.T.tolist()))
    assert (0, 0) in edges
    assert (1, 0) in edges
    assert (0, 1) in edges
    edge_lookup = {
        tuple(edge): features
        for edge, features in zip(
            graph.edge_index.T.tolist(), graph.edge_features, strict=True
        )
    }
    np.testing.assert_allclose(edge_lookup[(1, 0)], [-0.4, 0.4], atol=1e-6)


def test_radius_graph_neighbor_cap_is_deterministic() -> None:
    positions = np.asarray([0.0, 0.1, 9.9, 0.2, 9.8])
    graph = periodic_radius_graph(
        positions, box_length_m=10.0, radius_m=0.5, maximum_neighbors=3
    )
    senders_for_zero = graph.edge_index[0, graph.edge_index[1] == 0]
    np.testing.assert_array_equal(senders_for_zero, [0, 1, 2])
