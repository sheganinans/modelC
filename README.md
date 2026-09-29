# Model C v2.1

Standalone extraction of the **v2.1 Model C** plasma graph network, its training/evaluation code, frozen checkpoints, and recorded results.

This repository intentionally excludes the later field-coupled, solver-only, direct-force, energy-projection, phase-grid, FNO, and energetic-tail experiments from the source project.

Read the [integrated results and project status](RESULTS.md) for the complete
quantitative and visual assessment.

## Included

- Exact v2.1 encode-process-decode graph network: `src/modelc/model.py`
- Deterministic milestone training with optional deterministic prefetch: `src/modelc/ladder.py`
- Teacher-forced and complete autoregressive validation
- Profiling and compile/prefetch equivalence tools used for protocol v2.1
- Frozen checkpoints at 500, 2,000, 10,000, and 50,000 optimizer steps
- Complete 50,000-step training log, per-case validation records, gate decisions, and optimization evidence

The converted EPOCH trajectory dataset is copied under `data/primary/`, so the
working tree can train and evaluate Model C without the source project:

```text
data/primary/
├── primary.csv        # frozen parameters, split, and EPOCH seed for every case
├── normalization.json
├── pipeline-status.json
├── train/*.npz        # 940 trajectories
├── validation/*.npz   # 30 trajectories
└── test/*.npz         # 30 trajectories
```

The 19 GiB trajectory payload is versioned with Git LFS; the small manifest,
normalization, pipeline status, and per-case JSON metadata remain ordinary Git
objects. Cloning therefore requires Git LFS and enough LFS storage/bandwidth on
the chosen remote. The checkpoint embeds the exact normalization values; they
are also recorded in `runs/v2.1/normalization.json`.

Dataset generation was deterministic at the protocol level. The frozen
manifest was sampled with NumPy PCG64 parameter seed `250300274` and split seed
`14941475`; case `primary-NNNN` used EPOCH seed `8000000 + NNNN`. EPOCH
v4.19.5 commit `1d046504d4c2c2f4d24528656ca47635ef29766f` used a patch that
exposed the fixed seed in the input deck. Recreating numerically identical
trajectories still requires that patched simulator and the pinned build/runtime;
the Model C repository contains the frozen converted trajectories, not the
retired bulk SDF output or the EPOCH build system.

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

Install Git LFS before pulling the trajectory objects. Python 3.12 and `uv` are
also required:

```bash
git lfs install
git lfs pull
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

The model therefore did **not** pass the full development gate. Training was paused at 50,000 before the planned 200,000-step rung. See the [integrated results and project status](RESULTS.md) and the machine-readable records under `runs/v2.1/`.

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

## Phase 2 visualizations

Cache the final-checkpoint validation rollouts once, then generate the
case-level physics figures:

```bash
uv run modelc-evaluate \
  data/primary \
  runs/v2.1/ladder-seed-250300275/step-050000.pt \
  runs/v2.1/rollouts-step-050000 \
  --split validation

uv run modelc-rollout-figures \
  --dataset-root data/primary \
  --cache-directory runs/v2.1/rollouts-step-050000 \
  --output-directory figures/phase2
```

The rollout cache is intentionally ignored by Git. `figures/phase2/` contains:

- `horizon-errors.png`, with all-case position, field, deposited-density, and
  velocity-distribution error growth;
- `all-case-field-atlas.png`, covering all 30 validation trajectories;
- paired phase-space and dynamics figures for the six unique cases selected by
  the seven frozen scalar roles;
- `selection.json`, recording the pre-render selection policy and values;
- `phase2-data.npz`, the compact all-case horizon-error cache;
- `rollout-reproduction.json`, separating frozen 50,000-step selection metrics
  from metrics recomputed from the fresh CUDA rollout cache; and
- `manifest.json`, recording source artifacts and derivations.

The dynamics figures cover electric field, deposited density, Fourier modes,
particle/field/total energy, and velocity distributions. Full autoregressive
CUDA inference is not bitwise stable after chaotic error amplification: the
fresh cache agreed with the frozen record on predicted stability and dominant
mode in 29 of 30 cases each. Representative selection therefore remains tied
to the frozen validation records; plotted annotations use the matching fresh
cached rollout.

## Tests

```bash
uv run pytest
```

The suite covers architecture gradients, periodic graph construction, deterministic training/prefetch behavior, physics diagnostics, and compatibility of the extracted final checkpoint.
