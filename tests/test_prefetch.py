from __future__ import annotations

from pathlib import Path

import numpy as np

from modelc.dataset.graph import RadiusGraph
from modelc.dataset.schema import GraphExample, NormalizationStats
from modelc.prefetch import DeterministicExamplePrefetcher
from modelc.training_core import (
    draw_training_example_spec,
    prepare_training_example,
)


class _SyntheticTrajectory:
    example_end_indices = range(7, 250)

    def __init__(self, path: Path):
        self.path = path

    def graph_example(
        self, end_index: int, stats: NormalizationStats
    ) -> GraphExample:
        path_index = int(self.path.stem.split("-")[-1])
        return GraphExample(
            node_features=np.asarray(
                [[float(path_index), float(end_index)] + [0.0] * 16],
                dtype=np.float32,
            ),
            graph=RadiusGraph(
                edge_index=np.asarray([[0], [0]], dtype=np.int64),
                edge_features=np.zeros((1, 2), dtype=np.float32),
            ),
            particle_acceleration_target=np.asarray([0.0], dtype=np.float32),
            field_target=np.asarray([], dtype=np.float32),
            current_wrapped_positions_m=np.asarray([0.0]),
            current_unwrapped_positions_m=np.asarray([0.0]),
            previous_velocity_m_s=np.asarray([0.0]),
            next_interval_s=1.0,
        )


def _stats() -> NormalizationStats:
    return NormalizationStats(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def test_prefetch_preserves_eager_sample_order_and_rng_state() -> None:
    paths = tuple(Path(f"case-{index}.npz") for index in range(5))
    loader = lambda path: _SyntheticTrajectory(path)
    eager_generator = np.random.Generator(np.random.PCG64(19))
    prefetched_generator = np.random.Generator(np.random.PCG64(19))
    eager = [
        prepare_training_example(
            draw_training_example_spec(paths, loader, eager_generator),
            loader,
            _stats(),
        ).node_features.copy()
        for _ in range(12)
    ]
    prefetcher = DeterministicExamplePrefetcher(
        train_paths=paths,
        load_trajectory=loader,
        generator=prefetched_generator,
        stats=_stats(),
        total_examples=12,
        workers=1,
        queue_depth=4,
    )
    prefetched = []
    for _ in range(6):
        prefetched.extend(example.node_features.copy() for example in prefetcher.take(2))
    assert prefetcher.complete
    prefetcher.close()
    for expected, actual in zip(eager, prefetched, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert prefetched_generator.bit_generator.state == eager_generator.bit_generator.state


def test_prefetch_tracks_rng_state_at_consumed_boundary() -> None:
    paths = tuple(Path(f"case-{index}.npz") for index in range(5))
    loader = lambda path: _SyntheticTrajectory(path)
    eager_generator = np.random.Generator(np.random.PCG64(23))
    for _ in range(2):
        draw_training_example_spec(paths, loader, eager_generator)
    expected_state = eager_generator.bit_generator.state
    prefetched_generator = np.random.Generator(np.random.PCG64(23))
    prefetcher = DeterministicExamplePrefetcher(
        train_paths=paths,
        load_trajectory=loader,
        generator=prefetched_generator,
        stats=_stats(),
        total_examples=12,
        workers=1,
        queue_depth=4,
    )
    prefetcher.take(2)
    assert prefetcher.consumed_generator_state == expected_state
    assert prefetched_generator.bit_generator.state != expected_state
    prefetcher.close()
