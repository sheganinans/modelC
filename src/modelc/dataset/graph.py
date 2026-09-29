"""Deterministic one-dimensional periodic radius graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from modelc.dataset.periodic import minimum_image_displacement


@dataclass(frozen=True, slots=True)
class RadiusGraph:
    """Directed sender-to-receiver graph with normalized geometric features."""

    edge_index: np.ndarray
    edge_features: np.ndarray


def periodic_radius_graph(
    positions_m: np.ndarray,
    *,
    box_length_m: float,
    radius_m: float,
    maximum_neighbors: int,
) -> RadiusGraph:
    """Build a deterministic directed graph, including self edges.

    Each receiver keeps its nearest senders. Equal-distance ties are resolved by
    sender index, and the strict distance cutoff matches PyG ``radius_graph``.
    """

    positions = np.asarray(positions_m, dtype=np.float64)
    if positions.ndim != 1:
        raise ValueError("positions must be a vector")
    if np.any((positions < 0.0) | (positions >= box_length_m)):
        raise ValueError("positions must lie in [0, box_length)")
    if radius_m <= 0.0 or radius_m >= 0.5 * box_length_m:
        raise ValueError("radius must lie in (0, box_length/2)")
    if maximum_neighbors < 1:
        raise ValueError("maximum_neighbors must be positive")

    tree = cKDTree(positions[:, None], boxsize=box_length_m)
    neighborhoods = tree.query_ball_point(positions[:, None], radius_m)
    senders: list[np.ndarray] = []
    receivers: list[np.ndarray] = []
    displacements: list[np.ndarray] = []
    for receiver, candidates in enumerate(neighborhoods):
        candidate_array = np.asarray(candidates, dtype=np.int64)
        displacement = minimum_image_displacement(
            positions[candidate_array] - positions[receiver], box_length_m
        )
        inside = np.abs(displacement) < radius_m
        candidate_array = candidate_array[inside]
        displacement = displacement[inside]
        ordering = np.lexsort((candidate_array, np.abs(displacement)))
        ordering = ordering[:maximum_neighbors]
        candidate_array = candidate_array[ordering]
        displacement = displacement[ordering]
        senders.append(candidate_array)
        receivers.append(np.full(len(candidate_array), receiver, dtype=np.int64))
        displacements.append(displacement)

    sender_array = np.concatenate(senders)
    receiver_array = np.concatenate(receivers)
    normalized_displacement = np.concatenate(displacements) / radius_m
    features = np.column_stack(
        (normalized_displacement, np.abs(normalized_displacement))
    ).astype(np.float32)
    return RadiusGraph(
        edge_index=np.vstack((sender_array, receiver_array)),
        edge_features=features,
    )
