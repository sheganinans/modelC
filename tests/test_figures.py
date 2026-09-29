from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from modelc.figures_cli import (
    dominant_mode_confusion,
    load_training_series,
    stability_confusion,
)


def _training_record(step: int) -> dict[str, object]:
    record: dict[str, object] = {
        "step": step,
        "elapsed_s": 2.5 * step,
        "learning_rate": 1.0e-3,
        "acceleration_loss": 1.0 / step,
        "field_loss": 2.0 / step,
    }
    if step == 2:
        record["teacher_validation"] = {
            "acceleration_mse_to_persistence_ratio": 0.25,
            "field_mse_to_persistence_ratio": 0.5,
            "median_normalized_acceleration_mse": 0.1,
            "median_normalized_field_mse": 0.2,
        }
    return record


def test_training_parser_extracts_dense_and_validation_series(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training.jsonl"
    path.write_text(
        "\n".join(json.dumps(_training_record(step)) for step in range(1, 4))
        + "\n",
        encoding="utf-8",
    )

    series = load_training_series(path)

    np.testing.assert_array_equal(series.step, [1, 2, 3])
    np.testing.assert_allclose(series.acceleration_loss, [1.0, 0.5, 1.0 / 3.0])
    np.testing.assert_array_equal(series.teacher_step, [2])
    np.testing.assert_allclose(series.teacher_acceleration_ratio, [0.25])
    np.testing.assert_allclose(series.teacher_field_ratio, [0.5])


def test_training_parser_rejects_noncontiguous_steps(tmp_path: Path) -> None:
    path = tmp_path / "training.jsonl"
    path.write_text(
        json.dumps(_training_record(1))
        + "\n"
        + json.dumps(_training_record(3))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not contiguous"):
        load_training_series(path)


def test_confusion_matrices_preserve_truth_prediction_orientation() -> None:
    records = [
        {
            "epoch_dominant_mode": 3,
            "predicted_dominant_mode": 3,
            "epoch_empirical_unstable": False,
            "predicted_empirical_unstable": False,
        },
        {
            "epoch_dominant_mode": 3,
            "predicted_dominant_mode": 4,
            "epoch_empirical_unstable": True,
            "predicted_empirical_unstable": False,
        },
        {
            "epoch_dominant_mode": 4,
            "predicted_dominant_mode": 3,
            "epoch_empirical_unstable": True,
            "predicted_empirical_unstable": True,
        },
    ]

    modes, mode_matrix = dominant_mode_confusion(records)
    np.testing.assert_array_equal(modes, [3, 4])
    np.testing.assert_array_equal(mode_matrix, [[1, 1], [1, 0]])
    np.testing.assert_array_equal(stability_confusion(records), [[1, 0], [1, 1]])
