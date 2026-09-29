"""Compare eager and dynamic-compiled Model C outputs, losses, and gradients."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.model import ModelC
from modelc.training_core import (
    draw_training_example_spec,
    prepare_training_example,
)


def _evaluate(
    model: torch.nn.Module,
    example,
    *,
    device: torch.device,
) -> tuple[np.ndarray, float, list[np.ndarray]]:
    model.train()
    model.zero_grad(set_to_none=True)
    nodes = torch.from_numpy(example.node_features).to(device)
    edges = torch.from_numpy(example.graph.edge_features).to(device)
    edge_index = torch.from_numpy(example.graph.edge_index).to(device)
    particle_count = len(example.particle_acceleration_target)
    acceleration_target = torch.from_numpy(
        example.particle_acceleration_target
    ).to(device)
    field_target = torch.from_numpy(example.field_target).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(nodes, edges, edge_index)
        loss = F.mse_loss(
            output[:particle_count, 0], acceleration_target
        ) + F.mse_loss(output[particle_count:, 1], field_target)
    loss.backward()
    torch.cuda.synchronize(device)
    gradients = [
        parameter.grad.detach().float().cpu().numpy().copy()
        for parameter in model.parameters()
    ]
    return output.detach().float().cpu().numpy(), float(loss.detach()), gradients


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("compile equivalence requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stats = NormalizationStats(**checkpoint["normalization"])
    train_paths = tuple(sorted((args.dataset_root / "train").glob("*.npz")))

    @lru_cache(maxsize=16)
    def load_trajectory(path: Path) -> Trajectory:
        return Trajectory(path)

    generator = np.random.Generator(np.random.PCG64())
    generator.bit_generator.state = checkpoint["numpy_generator_state"]
    spec = draw_training_example_spec(train_paths, load_trajectory, generator)
    example = prepare_training_example(spec, load_trajectory, stats)
    model = ModelC(checkpoint_processor=True).to(device)
    model.load_state_dict(checkpoint["model"])
    eager_output, eager_loss, eager_gradients = _evaluate(
        model, example, device=device
    )
    model.zero_grad(set_to_none=True)
    compiled = torch.compile(model, backend="inductor", dynamic=True)
    result: dict[str, object]
    try:
        compiled_output, compiled_loss, compiled_gradients = _evaluate(
            compiled, example, device=device
        )
        output_difference = compiled_output - eager_output
        gradient_squared_error = 0.0
        gradient_squared_reference = 0.0
        gradient_max_abs = 0.0
        for eager, candidate in zip(
            eager_gradients, compiled_gradients, strict=True
        ):
            difference = candidate - eager
            gradient_squared_error += float(np.sum(difference.astype(float) ** 2))
            gradient_squared_reference += float(np.sum(eager.astype(float) ** 2))
            gradient_max_abs = max(
                gradient_max_abs, float(np.max(np.abs(difference)))
            )
        output_max_abs = float(np.max(np.abs(output_difference)))
        loss_relative = abs(compiled_loss - eager_loss) / max(
            abs(eager_loss), np.finfo(float).tiny
        )
        gradient_relative_l2 = float(
            np.sqrt(gradient_squared_error)
            / max(np.sqrt(gradient_squared_reference), np.finfo(float).tiny)
        )
        result = {
            "status": "accepted" if (
                output_max_abs <= 0.02
                and loss_relative <= 0.01
                and gradient_relative_l2 <= 0.02
            ) else "rejected",
            "example_path": str(spec.path),
            "example_end_index": spec.end_index,
            "edge_index_sha256": hashlib.sha256(
                example.graph.edge_index.tobytes()
            ).hexdigest(),
            "edge_features_sha256": hashlib.sha256(
                example.graph.edge_features.tobytes()
            ).hexdigest(),
            "eager_loss": eager_loss,
            "compiled_loss": compiled_loss,
            "loss_relative_difference": loss_relative,
            "output_max_abs_difference": output_max_abs,
            "output_rmse_difference": float(
                np.sqrt(np.mean(output_difference.astype(float) ** 2))
            ),
            "gradient_relative_l2_difference": gradient_relative_l2,
            "gradient_max_abs_difference": gradient_max_abs,
            "thresholds": {
                "output_max_abs": 0.02,
                "loss_relative": 0.01,
                "gradient_relative_l2": 0.02,
            },
        }
    except Exception as error:
        result = {
            "status": "rejected",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
