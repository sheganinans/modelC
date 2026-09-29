"""Periodic coordinate operations shared by conversion, graphs, and metrics."""

from __future__ import annotations

import numpy as np


def minimum_image_displacement(
    displacement_m: np.ndarray | float, box_length_m: float
) -> np.ndarray:
    """Map displacements to the half-open interval [-L/2, L/2)."""

    if box_length_m <= 0.0:
        raise ValueError("box length must be positive")
    displacement = np.asarray(displacement_m, dtype=np.float64)
    return (displacement + 0.5 * box_length_m) % box_length_m - 0.5 * box_length_m


def unwrap_positions(wrapped_positions_m: np.ndarray, box_length_m: float) -> np.ndarray:
    """Unwrap a time-major periodic position history with minimum-image steps."""

    wrapped = np.asarray(wrapped_positions_m, dtype=np.float64)
    if wrapped.ndim < 1 or wrapped.shape[0] < 1:
        raise ValueError("positions must contain a nonempty time dimension")
    if np.any((wrapped < 0.0) | (wrapped >= box_length_m)):
        raise ValueError("wrapped positions must lie in [0, box_length)")
    result = np.empty_like(wrapped)
    result[0] = wrapped[0]
    if len(wrapped) > 1:
        increments = minimum_image_displacement(np.diff(wrapped, axis=0), box_length_m)
        result[1:] = wrapped[0] + np.cumsum(increments, axis=0)
    return result


def wrap_positions(unwrapped_positions_m: np.ndarray, box_length_m: float) -> np.ndarray:
    """Wrap positions into [0, L)."""

    if box_length_m <= 0.0:
        raise ValueError("box length must be positive")
    return np.mod(np.asarray(unwrapped_positions_m, dtype=np.float64), box_length_m)
