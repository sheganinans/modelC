from __future__ import annotations

from pathlib import Path

from modelc.checkpoint_cli import inspect_checkpoint


def test_final_v21_checkpoint_matches_extracted_model() -> None:
    checkpoint = Path(
        "runs/v2.1/ladder-seed-250300275/step-050000.pt"
    )
    summary = inspect_checkpoint(checkpoint)
    assert summary["sha256"] == (
        "6b8d16c3cd6ea9b1bdc9af9bd5712c02f390194971065e39f26e785f984156c5"
    )
    assert summary["step"] == 50_000
    assert summary["seed"] == 250_300_275
    assert summary["parameter_count"] == 3_116_945
    assert summary["protocol_version"] == "2.1"
