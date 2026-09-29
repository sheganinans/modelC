from __future__ import annotations

from pathlib import Path

import pytest

from modelc.dataset.schema import NormalizationStats
from modelc.ladder import _completed_log_records, train_ladder


def _stats() -> NormalizationStats:
    return NormalizationStats(
        velocity_mean_m_s=0.0,
        velocity_std_m_s=1.0,
        acceleration_mean_m_s2=0.0,
        acceleration_std_m_s2=1.0,
        electric_field_mean_v_m=0.0,
        electric_field_std_v_m=1.0,
        weight_min=0.0,
        weight_max=1.0,
    )


def test_v2_ladder_requires_full_validation_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly 30"):
        train_ladder(
            train_paths=(Path("train.npz"),),
            validation_paths=tuple(Path(f"validation-{index}.npz") for index in range(29)),
            stats=_stats(),
            output_directory=tmp_path,
            seed=1,
            milestones=(500,),
        )


def test_v2_ladder_requires_sorted_unique_milestones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sorted, and unique"):
        train_ladder(
            train_paths=(Path("train.npz"),),
            validation_paths=tuple(Path(f"validation-{index}.npz") for index in range(30)),
            stats=_stats(),
            output_directory=tmp_path,
            seed=1,
            milestones=(500, 500),
        )


def test_resume_discards_torn_final_log_record(tmp_path: Path) -> None:
    log_path = tmp_path / "training.jsonl"
    log_path.write_bytes(b'{"step": 1}\n{"step": 2}\n\x00\x00')
    assert _completed_log_records(log_path, 1) == ['{"step": 1}']
