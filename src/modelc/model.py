"""Encode-process-decode graph network used for Model C."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _mlp(
    input_width: int,
    output_width: int,
    *,
    hidden_width: int,
    layer_norm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(input_width, hidden_width),
        nn.ReLU(),
        nn.Linear(hidden_width, output_width),
    ]
    if layer_norm:
        layers.append(nn.LayerNorm(output_width))
    return nn.Sequential(*layers)


class InteractionBlock(nn.Module):
    """One residual interaction-network message-passing step."""

    def __init__(self, latent_width: int, hidden_width: int):
        super().__init__()
        self.edge_mlp = _mlp(
            3 * latent_width,
            latent_width,
            hidden_width=hidden_width,
            layer_norm=True,
        )
        self.node_mlp = _mlp(
            2 * latent_width,
            latent_width,
            hidden_width=hidden_width,
            layer_norm=True,
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        senders, receivers = edge_index
        edge_update = self.edge_mlp(
            torch.cat((nodes[receivers], nodes[senders], edges), dim=-1)
        )
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(0, receivers, edge_update)
        node_update = self.node_mlp(torch.cat((nodes, aggregate), dim=-1))
        return nodes + node_update, edges + edge_update


class ModelC(nn.Module):
    """Published Model C dimensions with independent processor parameters."""

    def __init__(
        self,
        *,
        node_input_width: int = 18,
        edge_input_width: int = 2,
        latent_width: int = 209,
        hidden_width: int = 185,
        message_passing_steps: int = 11,
        output_width: int = 2,
        checkpoint_processor: bool = True,
    ):
        super().__init__()
        self.checkpoint_processor = checkpoint_processor
        self.node_encoder = _mlp(
            node_input_width,
            latent_width,
            hidden_width=hidden_width,
            layer_norm=True,
        )
        self.edge_encoder = _mlp(
            edge_input_width,
            latent_width,
            hidden_width=hidden_width,
            layer_norm=True,
        )
        self.processor = nn.ModuleList(
            InteractionBlock(latent_width, hidden_width)
            for _ in range(message_passing_steps)
        )
        self.decoder = _mlp(
            latent_width,
            output_width,
            hidden_width=hidden_width,
            layer_norm=False,
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        nodes = self.node_encoder(node_features)
        edges = self.edge_encoder(edge_features)
        for block in self.processor:
            if self.training and self.checkpoint_processor:
                nodes, edges = checkpoint(
                    block, nodes, edges, edge_index, use_reentrant=False
                )
            else:
                nodes, edges = block(nodes, edges, edge_index)
        return self.decoder(nodes)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


