"""Validate and summarize a Model C v2.1 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from modelc.model import ModelC


def inspect_checkpoint(path: Path) -> dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ModelC(checkpoint_processor=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    observed_parameter_count = model.parameter_count
    recorded_parameter_count = int(checkpoint["parameter_count"])
    if observed_parameter_count != recorded_parameter_count:
        raise ValueError(
            "checkpoint parameter count does not match the Model C architecture"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path),
        "sha256": digest,
        "step": int(checkpoint["step"]),
        "seed": int(checkpoint["seed"]),
        "parameter_count": observed_parameter_count,
        "protocol_version": checkpoint["protocol_version"],
        "optimization": checkpoint["optimization"],
        "normalization": checkpoint["normalization"],
        "teacher_validation": checkpoint.get("teacher_validation"),
        "full_validation_summary": checkpoint.get("full_validation_summary"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        nargs="?",
        default=Path(
            "runs/v2.1/ladder-seed-250300275/step-050000.pt"
        ),
    )
    args = parser.parse_args()
    print(json.dumps(inspect_checkpoint(args.checkpoint), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
