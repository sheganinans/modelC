"""Learned-step trajectory schema, normalization, and graph examples."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modelc.dataset.graph import RadiusGraph, periodic_radius_graph


@dataclass(frozen=True, slots=True)
class NormalizationStats:
    velocity_mean_m_s: float
    velocity_std_m_s: float
    acceleration_mean_m_s2: float
    acceleration_std_m_s2: float
    electric_field_mean_v_m: float
    electric_field_std_v_m: float
    weight_min: float
    weight_max: float

    def write(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def read(cls, path: str | Path) -> "NormalizationStats":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True, slots=True)
class GraphExample:
    node_features: np.ndarray
    graph: RadiusGraph
    particle_acceleration_target: np.ndarray
    field_target: np.ndarray
    current_wrapped_positions_m: np.ndarray
    current_unwrapped_positions_m: np.ndarray
    previous_velocity_m_s: np.ndarray
    next_interval_s: float


class Trajectory:
    """Validated access to one converted NPZ trajectory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        archive = np.load(self.path, allow_pickle=False)
        self.case_id = str(archive["case_id"])
        self.split = str(archive["split"])
        self.box_length_m = float(archive["box_length_m"])
        self.temperature_K = float(archive["temperature_K"])
        self.drift_momentum_kg_m_s = float(archive["drift_momentum_kg_m_s"])
        self.beam_density_m_inv = float(archive["beam_density_m_inv"])
        self.epoch_seed = int(archive["epoch_seed"])
        self.times_s = archive["times_s"]
        self.wrapped_positions_m = archive["wrapped_positions_m"]
        self.unwrapped_positions_m = archive["unwrapped_positions_m"]
        self.momentum_kg_m_s = archive["momentum_kg_m_s"]
        self.particle_weight = archive["particle_weight"]
        self.particle_id = archive["particle_id"]
        self.particle_species = archive["particle_species"]
        self.x_grid_m = archive["x_grid_m"]
        self.electric_field_v_m = archive["electric_field_v_m"]
        self.electron_density_m_inv = archive["electron_density_m_inv"]
        self._validate()

    def _validate(self) -> None:
        snapshots, particles = self.wrapped_positions_m.shape
        if snapshots != 251 or particles != 3200:
            raise ValueError(f"{self.case_id}: unexpected particle history shape")
        if self.electric_field_v_m.shape != (snapshots, 400):
            raise ValueError(f"{self.case_id}: unexpected field history shape")
        if not np.all(np.diff(self.times_s) > 0.0):
            raise ValueError(f"{self.case_id}: non-increasing learned times")
        if not np.all(np.isfinite(self.unwrapped_positions_m)):
            raise ValueError(f"{self.case_id}: non-finite positions")

    @property
    def velocities_m_s(self) -> np.ndarray:
        intervals = np.diff(self.times_s)
        return np.diff(self.unwrapped_positions_m, axis=0) / intervals[:, None]

    @property
    def accelerations_m_s2(self) -> np.ndarray:
        velocities = self.velocities_m_s
        return np.diff(velocities, axis=0) / np.diff(self.times_s)[1:, None]

    @property
    def example_end_indices(self) -> range:
        return range(7, len(self.times_s) - 1)

    def graph_example(
        self,
        end_index: int,
        stats: NormalizationStats,
        *,
        radius_m: float = 2532.908790395294,
        maximum_neighbors: int = 128,
    ) -> GraphExample:
        if end_index not in self.example_end_indices:
            raise IndexError("end_index must leave eight input snapshots and one target")
        velocities = self.velocities_m_s
        velocity_history = velocities[end_index - 7 : end_index].T
        field_history = self.electric_field_v_m[end_index - 7 : end_index + 1].T
        particle_count = self.wrapped_positions_m.shape[1]
        field_count = self.x_grid_m.size
        node_count = particle_count + field_count
        node_features = np.zeros((node_count, 18), dtype=np.float32)
        node_features[:particle_count, :7] = (
            (velocity_history - stats.velocity_mean_m_s) / stats.velocity_std_m_s
        ).astype(np.float32)
        node_features[particle_count:, 7:15] = (
            (field_history - stats.electric_field_mean_v_m)
            / stats.electric_field_std_v_m
        ).astype(np.float32)
        weight_span = stats.weight_max - stats.weight_min
        if weight_span > 0.0:
            node_features[:particle_count, 15] = (
                (self.particle_weight - stats.weight_min) / weight_span
            ).astype(np.float32)
        else:
            node_features[:particle_count, 15] = 1.0
        node_features[:particle_count, 16] = 1.0
        node_features[particle_count:, 17] = 1.0
        current_wrapped = self.wrapped_positions_m[end_index]
        all_positions = np.concatenate((current_wrapped, self.x_grid_m))
        graph = periodic_radius_graph(
            all_positions,
            box_length_m=self.box_length_m,
            radius_m=radius_m,
            maximum_neighbors=maximum_neighbors,
        )
        acceleration = self.accelerations_m_s2[end_index - 1]
        acceleration_target = (
            (acceleration - stats.acceleration_mean_m_s2)
            / stats.acceleration_std_m_s2
        ).astype(np.float32)
        field_target = (
            (
                self.electric_field_v_m[end_index + 1]
                - stats.electric_field_mean_v_m
            )
            / stats.electric_field_std_v_m
        ).astype(np.float32)
        return GraphExample(
            node_features=node_features,
            graph=graph,
            particle_acceleration_target=acceleration_target,
            field_target=field_target,
            current_wrapped_positions_m=current_wrapped.copy(),
            current_unwrapped_positions_m=self.unwrapped_positions_m[end_index].copy(),
            previous_velocity_m_s=velocities[end_index - 1].copy(),
            next_interval_s=float(self.times_s[end_index + 1] - self.times_s[end_index]),
        )


@dataclass(slots=True)
class _Moments:
    count: int = 0
    mean: float = 0.0
    sum_squared_deviation: float = 0.0

    def update(self, values: np.ndarray) -> None:
        flat = np.asarray(values, dtype=np.float64).ravel()
        chunk_count = flat.size
        chunk_mean = float(flat.mean())
        chunk_m2 = float(np.sum((flat - chunk_mean) ** 2))
        if self.count == 0:
            self.count = chunk_count
            self.mean = chunk_mean
            self.sum_squared_deviation = chunk_m2
            return
        total = self.count + chunk_count
        delta = chunk_mean - self.mean
        self.sum_squared_deviation += (
            chunk_m2 + delta * delta * self.count * chunk_count / total
        )
        self.mean += delta * chunk_count / total
        self.count = total

    @property
    def standard_deviation(self) -> float:
        return float(np.sqrt(self.sum_squared_deviation / self.count))


def compute_normalization(paths: tuple[Path, ...]) -> NormalizationStats:
    """Compute scalar statistics exclusively from training trajectories."""

    if not paths:
        raise ValueError("at least one training trajectory is required")
    velocity = _Moments()
    acceleration = _Moments()
    field = _Moments()
    weight_min = float("inf")
    weight_max = float("-inf")
    for path in paths:
        trajectory = Trajectory(path)
        if trajectory.split != "train":
            raise ValueError(f"normalization input is not training data: {path}")
        velocity.update(trajectory.velocities_m_s)
        acceleration.update(trajectory.accelerations_m_s2[6:])
        field.update(trajectory.electric_field_v_m)
        weight_min = min(weight_min, float(trajectory.particle_weight.min()))
        weight_max = max(weight_max, float(trajectory.particle_weight.max()))
    standard_deviations = (
        velocity.standard_deviation,
        acceleration.standard_deviation,
        field.standard_deviation,
    )
    if any(value <= 0.0 for value in standard_deviations):
        raise ValueError("normalization standard deviations must be positive")
    return NormalizationStats(
        velocity_mean_m_s=velocity.mean,
        velocity_std_m_s=velocity.standard_deviation,
        acceleration_mean_m_s2=acceleration.mean,
        acceleration_std_m_s2=acceleration.standard_deviation,
        electric_field_mean_v_m=field.mean,
        electric_field_std_v_m=field.standard_deviation,
        weight_min=weight_min,
        weight_max=weight_max,
    )
