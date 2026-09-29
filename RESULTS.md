# Model C v2.1 results

## Provenance

- Protocol: `configs/protocol_v2_1.toml`
- Training seed: `250300275`
- Validation split: 30 fixed trajectories
- Effective batch size: 2 through gradient accumulation
- Deterministic prefetch: 1 worker, queue depth 4
- Selected metric: median complete-rollout periodic-position MSE over all 30 validation trajectories
- Completed budget: 50,000 optimizer steps

## Milestone progression

| Step | Acceleration / persistence | Field / persistence | Position MSE (km²) | Growth error | Stability | Exact mode | Energy ratio | All gates |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 500 | 0.106694 | 1.246301 | 4,180.731 | 42.54% | 70.00% | 10.00% | 1,215.46× | No |
| 2,000 | 0.054960 | 1.132397 | 5,840.922 | 26.32% | 86.67% | 23.33% | 2,442.10× | No |
| 10,000 | 0.008844 | 0.129423 | 2,270.194 | 21.62% | 73.33% | 50.00% | 697.20× | No |
| 50,000 | 0.000661 | 0.095452 | 1,309.642 | 1.91% | 96.67% | 76.67% | 75.39× | No |

At 50,000 steps, energy conservation was the only failed rollout gate. Median absolute total-energy drift was `0.04245985` for Model C versus `0.0005631853` for EPOCH, producing the `75.392×` ratio against a `10×` gate.

## Final 50,000-step validation

Teacher-forced:

- Median normalized acceleration MSE: `7.3036896e-05`
- Median normalized field MSE: `5.8252440e-04`
- Acceleration MSE / persistence: `0.0006605740`
- Field MSE / persistence: `0.0954519690`
- Both persistence baselines beaten: yes

Autoregressive rollout:

- All 30 cases finite: yes
- Median periodic position MSE: `1309.6416649588386 km²`
- Median unstable-case growth-rate relative error: `0.0190674299`
- Stability classification accuracy: `0.9666666667` against a `0.7` majority baseline
- Dominant-mode exact accuracy: `0.7666666667`
- Dominant-mode adjacent accuracy: `0.9`
- Median density-spectrum NRMSE: `0.8636311508`
- Median field-spectrum NRMSE: `0.8118736606`
- Energy-drift magnitude ratio: `75.3923324918`

## Checkpoints

| Step | SHA-256 |
|---:|---|
| 500 | `a0f0fdd1a1240344d7716be0f25aeb444a79f6ef3c4f02d8c67b4c17cbba974e` |
| 2,000 | `0405dc2909649b44af45bf9d3993120f26e233f4b7050032b326a257b75b7260` |
| 10,000 | `5fb5c45fc3de610b1f66d02a4a6f837abb55eea21a85005b60ed6b65e19ebfc8` |
| 50,000 | `6b8d16c3cd6ea9b1bdc9af9bd5712c02f390194971065e39f26e785f984156c5` |
| Selected best (step 50,000) | `50fa7edf0d5efbdddfba265a258ff84d8409e63a1825677ad12e412bde5082b5` |

Each `.pt` file contains model and optimizer state, normalization, RNG states, training metadata, teacher-forced metrics, and the full-validation summary. The canonical final artifact is `step-050000.pt`.

## Machine-readable evidence

- `runs/v2.1/assessment.json`: cross-milestone gate summary
- `runs/v2.1/ladder-seed-250300275/validation-step-*.json`: all 30 per-case rollout records at each milestone
- `runs/v2.1/ladder-seed-250300275/training.jsonl`: complete optimization log through step 50,000
- `runs/v2.1/continuation-decision-step-*.json`: frozen continuation decisions
- `runs/v2.1/optimization/*.json`: compile, prefetch, batching, and profile evidence
- `runs/v2.1/training-hold-step-050000.json`: final paused-run state
