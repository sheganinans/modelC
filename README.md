# Model C v2.1

Standalone extraction of the **v2.1 Model C** plasma graph network, its training/evaluation code, frozen checkpoints, and recorded results.

This repository intentionally excludes the later field-coupled, solver-only, direct-force, energy-projection, phase-grid, FNO, and energetic-tail experiments from the source project.

## Included

- Exact v2.1 encode-process-decode graph network: `src/modelc/model.py`
- Deterministic milestone training with optional deterministic prefetch: `src/modelc/ladder.py`
- Teacher-forced and complete autoregressive validation
- Profiling and compile/prefetch equivalence tools used for protocol v2.1
- Frozen checkpoints at 500, 2,000, 10,000, and 50,000 optimizer steps
- Complete 50,000-step training log, per-case validation records, gate decisions, and optimization evidence

Raw EPOCH trajectories are not duplicated. Evaluation and resumed training expect the original converted dataset layout:

```text
data/primary/
├── normalization.json
├── train/*.npz       # 940 trajectories
└── validation/*.npz  # 30 trajectories
```

The checkpoint embeds the exact normalization values; they are also recorded in `runs/v2.1/normalization.json`.

## Model

| Property | Value |
|---|---:|
| Node features | 18 |
| Edge features | 2 |
| Latent width | 209 |
| MLP hidden width | 185 |
| Message-passing steps | 11 |
| Outputs | 2 |
| Parameters | 3,116,945 |
| Input history | 8 snapshots |
| Graph radius | 2,532.908790395294 m |
| Maximum neighbors | 128 |

The two output channels are normalized particle acceleration and normalized electric field. The graph contains particle and field-grid nodes and is rebuilt autoregressively from predicted particle positions.

## Setup

Python 3.12 and `uv`:

```bash
uv sync
```

## Inspect the final checkpoint

```bash
uv run modelc-inspect
```

The command strictly loads the state dictionary into the extracted architecture and reports checkpoint metadata, validation summaries, and SHA-256.

Canonical final checkpoint:

```text
runs/v2.1/ladder-seed-250300275/step-050000.pt
SHA-256: 6b8d16c3cd6ea9b1bdc9af9bd5712c02f390194971065e39f26e785f984156c5
```

The selected `best.pt` and the milestone `step-050000.pt` contain identical model tensors but preserve their distinct original checkpoint metadata and SHA-256 values. The stale step-49,500 `resume.pt` and interrupted-run debris are omitted. Every distinct milestone checkpoint is retained.

## Evaluate

```bash
uv run modelc-evaluate \
  data/primary \
  runs/v2.1/ladder-seed-250300275/step-050000.pt \
  outputs/v2.1-validation \
  --split validation
```

CUDA is required for full rollout evaluation, matching the recorded protocol.

## Train or resume

```bash
uv run modelc-train \
  data/primary \
  runs/v2.1/ladder-seed-250300275 \
  --milestones 500 2000 10000 50000 200000 \
  --prefetch-workers 1 \
  --prefetch-queue-depth 4
```

The trainer resumes from the newest milestone or `resume.pt`, restores Python/NumPy/PyTorch RNG state, and drains deterministic prefetch at each milestone.

## Result

At 50,000 steps, all teacher-forced and rollout gates passed except energy drift:

| Metric | Result |
|---|---:|
| Acceleration MSE / persistence | 0.000660574 |
| Field MSE / persistence | 0.09545197 |
| Median periodic position MSE | 1,309.642 km² |
| Median unstable growth relative error | 1.9067% |
| Stability classification accuracy | 96.67% |
| Dominant-mode exact / adjacent accuracy | 76.67% / 90.00% |
| Median density / field spectrum NRMSE | 0.86363 / 0.81187 |
| Energy-drift magnitude ratio | 75.392× |

The model therefore did **not** pass the full development gate. Training was paused at 50,000 before the planned 200,000-step rung. See `RESULTS.md` and the machine-readable records under `runs/v2.1/`.

## Phase 1 visualizations

Generate the artifact-only training and validation figures:

```bash
uv run modelc-figures \
  --run-root runs/v2.1 \
  --output-directory figures/phase1
```

Generated outputs:

- `training-dynamics.png`
- `validation-overview.png`
- `validation-distributions.png`
- `energy-overview.png`
- `optimization-efficiency.png`
- `phase1-data.npz`, a compressed 56-column cache containing the 50,000 training updates, 100 teacher-forced validations, four rollout milestones, and 30 final validation cases
- `manifest.json`, recording source artifacts and row counts

The complete visualization roadmap is in `VISUALIZATION_PLAN.md`.

## Tests

```bash
uv run pytest
```

The suite covers architecture gradients, periodic graph construction, deterministic training/prefetch behavior, physics diagnostics, and compatibility of the extracted final checkpoint.
