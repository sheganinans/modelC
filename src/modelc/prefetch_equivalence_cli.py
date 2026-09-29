"""Verify deterministic prefetch preserves graphs, losses, and parameter updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from modelc.dataset.schema import NormalizationStats, Trajectory
from modelc.model import ModelC
from modelc.prefetch import DeterministicExamplePrefetcher
from modelc.schedule import learning_rate
from modelc.training_core import (
    draw_training_example_spec,
    model_c_optimization_step,
    prepare_training_example,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("prefetch equivalence requires CUDA")
    torch.use_deterministic_algorithms(True, warn_only=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    stats = NormalizationStats(**checkpoint["normalization"])
    train_paths = tuple(sorted((args.dataset_root / "train").glob("*.npz")))

    @lru_cache(maxsize=16)
    def load_trajectory(path: Path) -> Trajectory:
        return Trajectory(path)

    def reset_rng() -> np.random.Generator:
        generator = np.random.Generator(np.random.PCG64())
        generator.bit_generator.state = checkpoint["numpy_generator_state"]
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.random.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        return generator

    def run(prefetch: bool):
        generator = reset_rng()
        model = ModelC(checkpoint_processor=True).to(device)
        model.load_state_dict(checkpoint["model"])
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate(0))
        optimizer.load_state_dict(checkpoint["optimizer"])
        prefetcher = (
            DeterministicExamplePrefetcher(
                train_paths=train_paths,
                load_trajectory=load_trajectory,
                generator=generator,
                stats=stats,
                total_examples=args.updates * 2,
                workers=1,
                queue_depth=4,
            )
            if prefetch
            else None
        )
        records = []
        graph_hashes = []
        probe_example = None
        for offset in range(1, args.updates + 1):
            if prefetcher is not None:
                examples = prefetcher.take(2)
            else:
                examples = tuple(
                    prepare_training_example(
                        draw_training_example_spec(
                            train_paths, load_trajectory, generator
                        ),
                        load_trajectory,
                        stats,
                    )
                    for _ in range(2)
                )
            if probe_example is None:
                probe_example = examples[0]
            graph_hashes.extend(
                hashlib.sha256(
                    example.graph.edge_index.tobytes()
                    + example.graph.edge_features.tobytes()
                ).hexdigest()
                for example in examples
            )
            step = int(checkpoint["step"]) + offset
            records.append(
                model_c_optimization_step(
                    model=model,
                    optimizer=optimizer,
                    train_paths=train_paths,
                    load_trajectory=load_trajectory,
                    generator=generator,
                    stats=stats,
                    device=device,
                    step=step,
                    learning_rate=learning_rate(step),
                    gradient_accumulation=2,
                    prepared_examples=examples,
                )
            )
        if prefetcher is not None:
            if not prefetcher.complete:
                raise RuntimeError("prefetch did not drain")
            prefetcher.close()
        state = {
            key: value.detach().cpu().numpy().copy()
            for key, value in model.state_dict().items()
        }
        gradients = {
            name: parameter.grad.detach().cpu().numpy().copy()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        assert probe_example is not None
        probe_nodes = torch.from_numpy(probe_example.node_features).to(device)
        probe_edges = torch.from_numpy(probe_example.graph.edge_features).to(device)
        probe_index = torch.from_numpy(probe_example.graph.edge_index).to(device)
        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            probe_output = (
                model(probe_nodes, probe_edges, probe_index).float().cpu().numpy()
            )
        generator_state = generator.bit_generator.state
        del optimizer, model
        torch.cuda.empty_cache()
        return (
            records,
            graph_hashes,
            state,
            generator_state,
            probe_output,
            gradients,
        )

    def compare(left, right) -> dict[str, float]:
        (
            left_records,
            _,
            left_state,
            _,
            left_output,
            left_gradients,
        ) = left
        (
            right_records,
            _,
            right_state,
            _,
            right_output,
            right_gradients,
        ) = right
        gradient_difference_sq = sum(
            float(np.sum((right_gradients[key] - left_gradients[key]) ** 2))
            for key in left_gradients
        )
        gradient_reference_sq = sum(
            float(np.sum(left_gradients[key] ** 2)) for key in left_gradients
        )
        return {
            "parameter_max_abs_difference": max(
                float(np.max(np.abs(right_state[key] - left_state[key])))
                for key in left_state
            ),
            "acceleration_loss_max_abs_difference": max(
                abs(
                    float(left_record["acceleration_loss"])
                    - float(right_record["acceleration_loss"])
                )
                for left_record, right_record in zip(
                    left_records, right_records, strict=True
                )
            ),
            "field_loss_max_abs_difference": max(
                abs(
                    float(left_record["field_loss"])
                    - float(right_record["field_loss"])
                )
                for left_record, right_record in zip(
                    left_records, right_records, strict=True
                )
            ),
            "output_max_abs_difference": float(
                np.max(np.abs(right_output - left_output))
            ),
            "gradient_max_abs_difference": max(
                float(
                    np.max(np.abs(right_gradients[key] - left_gradients[key]))
                )
                for key in left_gradients
            ),
            "gradient_relative_l2_difference": (
                gradient_difference_sq / max(gradient_reference_sq, 1e-30)
            )
            ** 0.5,
        }

    eager_runs = [run(False) for _ in range(3)]
    prefetch_run = run(True)
    control_differences = [
        compare(eager_runs[left], eager_runs[right])
        for left, right in ((0, 1), (0, 2), (1, 2))
    ]
    prefetch_difference = compare(eager_runs[0], prefetch_run)
    absolute_floors = {
        "parameter_max_abs_difference": 1e-7,
        "acceleration_loss_max_abs_difference": 1e-7,
        "field_loss_max_abs_difference": 1e-7,
        "output_max_abs_difference": 1e-5,
        "gradient_max_abs_difference": 1e-7,
        "gradient_relative_l2_difference": 1e-6,
    }
    noise_multiplier = 2.0
    control_envelope = {
        key: max(control[key] for control in control_differences)
        for key in absolute_floors
    }
    tolerances = {
        key: max(absolute_floors[key], noise_multiplier * control_envelope[key])
        for key in absolute_floors
    }
    graph_exact = all(
        run_result[1] == eager_runs[0][1]
        for run_result in (*eager_runs[1:], prefetch_run)
    )
    generator_exact = all(
        run_result[3] == eager_runs[0][3]
        for run_result in (*eager_runs[1:], prefetch_run)
    )
    numerical_equivalence = all(
        prefetch_difference[key] <= tolerances[key] for key in tolerances
    )
    result = {
        "status": (
            "accepted"
            if graph_exact and generator_exact and numerical_equivalence
            else "rejected"
        ),
        "updates": args.updates,
        "eager_control_runs": len(eager_runs),
        "graphs_exact": graph_exact,
        "generator_state_exact": generator_exact,
        "numerical_equivalence": numerical_equivalence,
        "noise_multiplier": noise_multiplier,
        "absolute_floors": absolute_floors,
        "eager_repeat_control_envelope": control_envelope,
        "prefetch_vs_eager": prefetch_difference,
        "acceptance_tolerances": tolerances,
        "strict_zero_equivalence": all(
            difference == 0.0 for difference in prefetch_difference.values()
        ),
        "interpretation": (
            "Prefetch must preserve graphs and NumPy RNG state exactly; CUDA "
            "numeric deltas must stay within twice the maximum of three "
            "same-path eager repeat controls."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
