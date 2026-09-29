"""Evaluate a frozen Model C checkpoint on complete blind rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.metrics import evaluate_rollout
from modelc.model import ModelC
from modelc.rollout import rollout


def _finite_json(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    return value


def _aggregate(records: list[dict[str, object]], seed: int) -> dict[str, object]:
    numeric_keys = [
        key
        for key, value in records[0].items()
        if isinstance(value, float) and all(np.isfinite(record[key]) for record in records)
    ]
    generator = np.random.Generator(np.random.PCG64(seed))
    summary: dict[str, object] = {"case_count": len(records)}
    for key in numeric_keys:
        values = np.asarray([record[key] for record in records], dtype=np.float64)
        bootstrap = np.empty(2000, dtype=np.float64)
        for index in range(len(bootstrap)):
            sample = generator.choice(values, size=len(values), replace=True)
            bootstrap[index] = np.median(sample)
        summary[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "median_ci95": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
        }
    summary["all_finite"] = all(bool(record["finite"]) for record in records)
    summary["stability_classification_accuracy"] = float(
        np.mean(
            [
                record["epoch_empirical_unstable"]
                == record["predicted_empirical_unstable"]
                for record in records
            ]
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--bootstrap-seed", type=int, default=14941475)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("rollout evaluation requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stats = NormalizationStats(**checkpoint["normalization"])
    model = ModelC(checkpoint_processor=False).to(device)
    model.load_state_dict(checkpoint["model"])
    all_paths = tuple(sorted((args.dataset_root / args.split).glob("*.npz")))
    if not all_paths:
        parser.error(f"no trajectories found for split {args.split}")
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be non-negative and limit must be positive")
    stop = None if args.limit is None else args.offset + args.limit
    paths = all_paths[args.offset:stop]
    if not paths:
        parser.error("the requested trajectory slice is empty")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for path in paths:
        case_id = path.stem
        metrics_path = args.output_directory / f"{case_id}-metrics.json"
        rollout_path = args.output_directory / f"{case_id}-rollout.npz"
        if metrics_path.exists() and rollout_path.exists():
            print(f"{case_id}: already evaluated", flush=True)
            continue
        trajectory = Trajectory(path)
        prediction = rollout(model, trajectory, stats, device=device)
        metrics = evaluate_rollout(trajectory, prediction).to_dict()
        np.savez_compressed(
            args.output_directory / f"{trajectory.case_id}-rollout.npz",
            times_s=prediction.times_s,
            wrapped_positions_m=prediction.wrapped_positions_m,
            unwrapped_positions_m=prediction.unwrapped_positions_m,
            electric_field_v_m=prediction.electric_field_v_m,
        )
        metrics_path.write_text(
            json.dumps(_finite_json(metrics), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(_finite_json(metrics), sort_keys=True), flush=True)
    completed_metric_paths = [
        args.output_directory / f"{path.stem}-metrics.json"
        for path in all_paths
        if (args.output_directory / f"{path.stem}-metrics.json").exists()
    ]
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in completed_metric_paths
    ]
    aggregate = _aggregate(records, args.bootstrap_seed)
    (args.output_directory / "aggregate.json").write_text(
        json.dumps(_finite_json(aggregate), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_finite_json(aggregate), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
