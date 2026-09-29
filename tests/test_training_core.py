from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from modelc.dataset.graph import RadiusGraph
from modelc.dataset.schema import GraphExample, NormalizationStats
from modelc.model import ModelC
from modelc.training_core import model_c_optimization_step


class _SyntheticTrajectory:
    example_end_indices = range(7, 8)

    def graph_example(
        self, end_index: int, stats: NormalizationStats
    ) -> GraphExample:
        assert end_index == 7
        return GraphExample(
            node_features=np.zeros((3, 18), dtype=np.float32),
            graph=RadiusGraph(
                edge_index=np.asarray(
                    [[0, 1, 2, 0, 1], [0, 1, 2, 2, 2]], dtype=np.int64
                ),
                edge_features=np.zeros((5, 2), dtype=np.float32),
            ),
            particle_acceleration_target=np.asarray([0.5, -0.25], dtype=np.float32),
            field_target=np.asarray([0.75], dtype=np.float32),
            current_wrapped_positions_m=np.asarray([0.0, 1.0]),
            current_unwrapped_positions_m=np.asarray([0.0, 1.0]),
            previous_velocity_m_s=np.asarray([0.0, 0.0]),
            next_interval_s=1.0,
        )


def test_shared_optimization_step_updates_model_on_cpu() -> None:
    torch.manual_seed(4)
    model = ModelC(
        latent_width=8,
        hidden_width=8,
        message_passing_steps=1,
        checkpoint_processor=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    stats = NormalizationStats(
        velocity_mean_m_s=0.0,
        velocity_std_m_s=1.0,
        acceleration_mean_m_s2=0.0,
        acceleration_std_m_s2=1.0,
        electric_field_mean_v_m=0.0,
        electric_field_std_v_m=1.0,
        weight_min=0.0,
        weight_max=1.0,
    )
    before = tuple(parameter.detach().clone() for parameter in model.parameters())
    record = model_c_optimization_step(
        model=model,
        optimizer=optimizer,
        train_paths=(Path("synthetic.npz"),),
        load_trajectory=lambda _: _SyntheticTrajectory(),
        generator=np.random.Generator(np.random.PCG64(5)),
        stats=stats,
        device=torch.device("cpu"),
        step=1,
        learning_rate=1.0e-3,
        gradient_accumulation=1,
    )
    assert record["step"] == 1
    assert np.isfinite(record["acceleration_loss"])
    assert np.isfinite(record["field_loss"])
    assert any(
        not torch.equal(previous, current)
        for previous, current in zip(before, model.parameters(), strict=True)
    )
