"""Train protocol-v2 Model C at fixed logarithmic budget milestones."""

from __future__ import annotations

import argparse
from pathlib import Path

from modelc.dataset.schema import NormalizationStats, compute_normalization
from modelc.ladder import train_ladder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--seed", type=int, default=250300275)
    parser.add_argument(
        "--milestones",
        type=int,
        nargs="+",
        default=(500, 2000, 10000, 50000, 200000),
    )
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--teacher-validation-frequency", type=int, default=500)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--prefetch-workers", type=int, default=0)
    parser.add_argument("--prefetch-queue-depth", type=int, default=4)
    args = parser.parse_args()
    train_paths = tuple(sorted((args.dataset_root / "train").glob("*.npz")))
    validation_paths = tuple(
        sorted((args.dataset_root / "validation").glob("*.npz"))
    )
    stats_path = args.dataset_root / "normalization.json"
    if stats_path.exists():
        stats = NormalizationStats.read(stats_path)
    else:
        stats = compute_normalization(train_paths)
        stats.write(stats_path)
    checkpoint = train_ladder(
        train_paths=train_paths,
        validation_paths=validation_paths,
        stats=stats,
        output_directory=args.output_directory,
        seed=args.seed,
        milestones=tuple(args.milestones),
        gradient_accumulation=args.gradient_accumulation,
        teacher_validation_frequency=args.teacher_validation_frequency,
        resume=not args.no_resume,
        compile_model=args.compile_model,
        prefetch_workers=args.prefetch_workers,
        prefetch_queue_depth=args.prefetch_queue_depth,
    )
    print(checkpoint)


if __name__ == "__main__":
    main()
