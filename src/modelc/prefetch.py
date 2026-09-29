"""Bounded deterministic CPU graph prefetch for Model C training."""

from __future__ import annotations

from copy import deepcopy
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from modelc.dataset.schema import GraphExample, NormalizationStats, Trajectory
from modelc.training_core import TrainingExampleSpec, prepare_training_example


class DeterministicExamplePrefetcher:
    """Prepare a fixed RNG-ordered example segment without crossing checkpoints."""

    def __init__(
        self,
        *,
        train_paths: tuple[Path, ...],
        load_trajectory: Callable[[Path], Trajectory],
        generator: np.random.Generator,
        stats: NormalizationStats,
        total_examples: int,
        workers: int = 1,
        queue_depth: int = 4,
    ) -> None:
        if min(total_examples, workers, queue_depth) < 1:
            raise ValueError("prefetch counts must be positive")
        self._train_paths = train_paths
        self._load_trajectory = load_trajectory
        self._generator = generator
        self._stats = stats
        self._total_examples = total_examples
        self._scheduled = 0
        self._consumed = 0
        self._queue_depth = queue_depth
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="modelc-graph"
        )
        self._futures: deque[Future[GraphExample]] = deque()
        self._states_after_spec: deque[dict[str, object]] = deque()
        self._consumed_generator_state = deepcopy(generator.bit_generator.state)
        self._fill()

    def _draw_spec(self) -> TrainingExampleSpec:
        path = self._train_paths[
            int(self._generator.integers(len(self._train_paths)))
        ]
        end_index = int(self._generator.integers(7, 250))
        return TrainingExampleSpec(path=path, end_index=end_index)

    def _fill(self) -> None:
        while (
            len(self._futures) < self._queue_depth
            and self._scheduled < self._total_examples
        ):
            spec = self._draw_spec()
            self._states_after_spec.append(
                deepcopy(self._generator.bit_generator.state)
            )
            self._futures.append(
                self._executor.submit(
                    prepare_training_example,
                    spec,
                    self._load_trajectory,
                    self._stats,
                )
            )
            self._scheduled += 1

    def take(self, count: int) -> tuple[GraphExample, ...]:
        """Return the next prepared examples in exact sampled order."""

        if count < 1 or self._consumed + count > self._total_examples:
            raise ValueError("requested examples exceed the frozen segment")
        examples = []
        for _ in range(count):
            examples.append(self._futures.popleft().result())
            self._consumed_generator_state = self._states_after_spec.popleft()
        self._consumed += count
        self._fill()
        return tuple(examples)

    @property
    def consumed_generator_state(self) -> dict[str, object]:
        """Return RNG state immediately after the last consumed example."""

        return deepcopy(self._consumed_generator_state)

    @property
    def complete(self) -> bool:
        return self._consumed == self._total_examples and not self._futures

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "DeterministicExamplePrefetcher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
