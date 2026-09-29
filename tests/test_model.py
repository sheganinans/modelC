from __future__ import annotations

import torch

from modelc.model import ModelC


def test_model_c_tiny_network_preserves_node_output_shape() -> None:
    model = ModelC(
        node_input_width=5,
        edge_input_width=2,
        latent_width=8,
        hidden_width=7,
        message_passing_steps=2,
        checkpoint_processor=False,
    )
    nodes = torch.randn(4, 5)
    edges = torch.randn(6, 2)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 0, 2], [0, 1, 2, 3, 1, 1]], dtype=torch.long
    )
    output = model(nodes, edges, edge_index)
    assert output.shape == (4, 2)
    output.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
