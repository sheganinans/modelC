# Model C v2.1: integrated project status

## Executive conclusion

Model C v2.1 is a strong learned approximation of the development-set plasma
instability, but it is not a conservative long-horizon dynamical system.

The final 50,000-step checkpoint:

- beats both one-step persistence baselines by large margins;
- reproduces unstable-case growth rates, stability labels, and dominant spatial
  modes well on the 30-case development split;
- keeps all autoregressive rollouts finite and passes every frozen development
  gate except energy conservation; and
- accumulates substantial field, density, phase-space, and energy errors over
  long horizons even when position error remains modest.

The visual evidence does not overturn the scalar assessment. It explains it.
Model C learns the onset and large-scale morphology of the instability, then
progressively loses phase and field–particle consistency. The remaining energy
failure is not an isolated bad case or a plotting artifact.

**Current decision:** freeze 50,000 steps as the characterized Model C v2.1
baseline. Keep the 200,000-step rung mechanically resumable, but do not resume
it by default without a specific hypothesis for improving conservation. Defer
the planned checkpoint-comparison, animation, and HTML-atlas visualization
phases: they would mostly repackage evidence already established by Phases 1
and 2.

---

## 1. What was built and evaluated

Model C is a 3,116,945-parameter encode–process–decode graph network with:

- 3,200 particle nodes and 400 electric-field grid nodes;
- an eight-snapshot input history;
- 18 node features and two edge features;
- 11 independent message-passing blocks;
- direct normalized particle-acceleration and next-field outputs; and
- autoregressive kick/drift integration with a graph rebuilt from predicted
  particle positions.

The completed protocol used:

| Item | Frozen value |
|---|---:|
| Training trajectories | 940 |
| Development/validation trajectories | 30 |
| Test trajectories | 30, not used for this development decision |
| Training seed | `250300275` |
| Completed optimizer steps | 50,000 |
| Effective batch size | 2 |
| Teacher validation frequency | 500 steps |
| Full-rollout milestones | 500, 2,000, 10,000, 50,000 |
| Final checkpoint | `runs/v2.1/ladder-seed-250300275/step-050000.pt` |
| Final checkpoint SHA-256 | `6b8d16c3cd6ea9b1bdc9af9bd5712c02f390194971065e39f26e785f984156c5` |

The canonical protocol is
[`configs/protocol_v2_1.toml`](configs/protocol_v2_1.toml); the machine-readable
gate assessment is
[`runs/v2.1/assessment.json`](runs/v2.1/assessment.json).

All retained checkpoint artifacts:

| Step | SHA-256 |
|---:|---|
| 500 | `a0f0fdd1a1240344d7716be0f25aeb444a79f6ef3c4f02d8c67b4c17cbba974e` |
| 2,000 | `0405dc2909649b44af45bf9d3993120f26e233f4b7050032b326a257b75b7260` |
| 10,000 | `5fb5c45fc3de610b1f66d02a4a6f837abb55eea21a85005b60ed6b65e19ebfc8` |
| 50,000 | `6b8d16c3cd6ea9b1bdc9af9bd5712c02f390194971065e39f26e785f984156c5` |
| Selected `best.pt` | `50fa7edf0d5efbdddfba265a258ff84d8409e63a1825677ad12e412bde5082b5` |

---

## 2. Training outcome

![Training dynamics](figures/phase1/training-dynamics.png)

The milestone progression is unambiguous:

| Step | Acceleration / persistence | Field / persistence | Position MSE | Unstable growth error | Stability | Exact mode | Energy ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.106694 | 1.246301 | 4,180.731 km² | 42.54% | 70.00% | 10.00% | 1,215.46× |
| 2,000 | 0.054960 | 1.132397 | 5,840.922 km² | 26.32% | 86.67% | 23.33% | 2,442.10× |
| 10,000 | 0.008844 | 0.129423 | 2,270.194 km² | 21.62% | 73.33% | 50.00% | 697.20× |
| 50,000 | **0.000661** | **0.095452** | **1,309.642 km²** | **1.91%** | **96.67%** | **76.67%** | **75.39×** |

Final teacher-forced normalized MSEs were `7.3036896e-05` for acceleration and
`5.8252440e-04` for field. Their exact persistence ratios were
`0.0006605740468` and `0.0954519690186`, respectively.

### Interpretation

1. **The network learned both output heads.** At 50,000 steps the acceleration
   MSE is 0.066% of its persistence baseline and the field MSE is 9.55% of its
   persistence baseline.
2. **One-step quality translated into useful autoregressive physics.** Growth,
   stability, mode selection, and position error all improved materially by
   50,000 steps.
3. **Improvement was not monotone at early milestones.** Position, stability,
   and energy worsened between some early checkpoints. Full rollouts—not
   training loss alone—were necessary for selection.
4. **Energy improved dramatically but remained disqualifying.** The energy
   ratio fell from 697.20× at 10,000 steps to 75.39× at 50,000 steps, but the
   frozen gate requires at most 10×.

The frozen continuation rule therefore returned `continue_to_200000`: every
tracked failed metric had improved by more than 10%. That historical decision
is preserved in
[`continuation-decision-step-050000.json`](runs/v2.1/continuation-decision-step-050000.json).
The run was subsequently paused by the user before the 200,000-step rung, as
recorded in
[`training-hold-step-050000.json`](runs/v2.1/training-hold-step-050000.json).

The distinction matters: the protocol said that diminishing optimization
returns had not yet been demonstrated. The present project judgment is instead
that additional training on the same objective has weak scientific leverage on
the sole remaining failure, because that objective contains no conservation
constraint.

---

## 3. Final aggregate validation

![Aggregate validation](figures/phase1/validation-overview.png)

At 50,000 steps:

| Metric | Result | Interpretation |
|---|---:|---|
| All rollouts finite | 30/30 | Numerical stability passed |
| Median periodic position MSE | 1,309.642 km² | Passed 9,492.67 km² gate |
| Median unstable growth error | 1.9067% | Passed 15% gate |
| Stability accuracy | 29/30 = 96.67% | Above 70% majority baseline |
| Dominant mode, exact | 23/30 = 76.67% | Materially above chance |
| Dominant mode, adjacent | 27/30 = 90.00% | Most misses remain nearby |
| Median density-spectrum NRMSE | 0.86363 | Spectral structure is useful but imperfect |
| Median field-spectrum NRMSE | 0.81187 | Same conclusion for the field |
| Energy-drift ratio | **75.392×** | Failed the 10× gate |

The parity and confusion plots show that the positive result is not supported
only by one favorable case. Growth and stability are broadly captured across
the development split. The distribution panels also prevent the medians from
hiding the long error tails.

### What can be claimed

- Model C learned a useful reduced approximation to the instability on the
  fixed development distribution.
- It learned substantially more than persistence and preserved physically
  meaningful growth and mode information under autoregressive rollout.
- It is a credible baseline for studying learned plasma dynamics.

### What cannot be claimed

- It is not an energy-conserving simulator.
- It has not passed the complete frozen development gate.
- It has not been confirmed on a fresh panel.
- The v2.1 result covers one model-training seed, not a multi-seed scientific
  claim.
- Good position or growth metrics do not imply correct field–particle energy
  exchange.

The assessment therefore correctly records `do not generate fresh panel`.
Using the blind test panel to rescue or refine a failed development result would
break the frozen protocol.

---

## 4. Energy is the decisive failure

![Energy overview](figures/phase1/energy-overview.png)

The aggregate median absolute drift is:

- EPOCH: `0.0005631853`;
- Model C: `0.04245985`; and
- ratio of aggregate medians: **75.392×**.

This is not merely a denominator artifact. Case-level Model C drift is commonly
one to two orders of magnitude larger than EPOCH drift, and the error occurs in
cases that otherwise have good growth or position metrics.

The clearest example is stable case `primary-0195`:

![Stable energy-failure case](figures/phase2/primary-0195-dynamics.png)

For the freshly cached rollout shown above:

- periodic position MSE is only 263 km²;
- the trajectory remains classified stable;
- the dominant mode changes from 12 to 7; and
- Model C total-energy drift is 21.20%.

The field spacetime panel shows a persistent oscillatory pattern absent from the
EPOCH reference. The phase-space and final velocity distribution remain
superficially plausible. This case demonstrates why particle-position accuracy
alone is not an adequate physical criterion.

**Diagnosis:** the learned acceleration head and independently learned field
head can each fit their supervised targets while their autoregressive exchange
of particle and field energy becomes inconsistent. More optimization may
reduce this incidentally, as it did between 10,000 and 50,000 steps, but the
architecture and loss do not enforce the invariant.

---

## 5. Error growth over the forecast horizon

![Horizon errors](figures/phase2/horizon-errors.png)

The Phase 2 cache resolves where the long-horizon failure develops. Values
below are medians across all 30 freshly recomputed rollouts:

| Forecast horizon | Position MSE | Field NRMSE | Density NRMSE | Velocity-distribution W₁ |
|---:|---:|---:|---:|---:|
| 0 ms | 0 km² | 0.000 | 0.629 | 0 km/s |
| 10.2 ms | 0.98 km² | 0.402 | 1.353 | 189 km/s |
| 40.2 ms | 29.1 km² | 1.041 | 1.699 | 144 km/s |
| 60.0 ms | 137.5 km² | 1.189 | 1.677 | 152 km/s |
| 90.0 ms | 675.5 km² | 1.450 | 1.703 | 158 km/s |
| 120.0 ms | 3,248.8 km² | 1.519 | 1.703 | 169 km/s |
| 145.2 ms | 6,656.8 km² | 1.560 | 1.699 | 214 km/s |

The nonzero density error at horizon zero is a measurement floor: predicted
particle positions are exact through initialization, but the model-side density
uses histogram deposition while the reference is EPOCH's grid density. It
should not be interpreted as an instantaneous model rollout error.

Three regimes are visible:

1. **Immediate field/distribution sensitivity.** Field and deposited-density
   errors grow while position error is still negligible.
2. **Useful intermediate dynamics.** Through roughly 40–60 ms, the model often
   captures growth and coherent structures despite increasing field error.
3. **Late autoregressive decorrelation.** Position error accelerates after
   approximately 60 ms; the 90th-percentile position MSE exceeds 12,000 km² by
   90 ms and approaches 20,000 km² late in the rollout.

This bridges the excellent teacher-forced result and the weaker long-horizon
behavior: one-step prediction is genuinely strong, but repeated field and
acceleration errors alter phase and energy exchange until trajectories
separate.

---

## 6. What representative cases add

Representative cases were selected from scalar metrics before rendering. The
seven roles and six unique case IDs are frozen in
[`figures/phase2/selection.json`](figures/phase2/selection.json).

### Median unstable case: learned morphology, late phase loss

![Median unstable dynamics](figures/phase2/primary-0356-dynamics.png)

`primary-0356` is the median-position-error unstable case. In the fresh cache:

- EPOCH and Model C are both unstable;
- dominant mode is exactly 6 in both;
- growth error is 1.33%;
- position MSE is 5,453 km²; and
- Model C energy drift is −3.39%.

The field and density spacetime panels show correct large-scale growth and
saturation structure. Phase-space vortices remain recognizable near
saturation. Late-time residuals show phase displacement and topology loss even
though the instability classification and dominant mode remain correct.

![Median unstable phase space](figures/phase2/primary-0356-phase-space.png)

### Largest-position mode miss: right instability, wrong mode

![Largest-position mode miss](figures/phase2/primary-0118-dynamics.png)

For `primary-0118`, Model C correctly predicts instability and has a 4.27%
growth error, but changes the dominant mode from 3 to 4 and reaches 8,709 km²
position MSE in the fresh rollout. The model captures that an instability grows
without preserving the exact spatial organization.

### Stable median: low particle error does not guarantee field fidelity

[`primary-0881`](figures/phase2/primary-0881-dynamics.png) remains stable and
has only 922 km² position MSE in the fresh cache, while its dominant mode moves
from 8 to 13 and energy drifts by −5.55%. Its velocity distributions remain
close. This is another example of metric separation: particle marginals can
look good while field dynamics are wrong.

### All-case coverage

![All-case field atlas](figures/phase2/all-case-field-atlas.png)

The atlas confirms that the selected examples are not carrying the conclusion
alone. Unstable cases generally reproduce the broad rise and saturation of
field amplitude. Stable cases expose recurring spurious oscillations and
amplitude bias. The main qualitative failure mode is not explosion; it is
plausible but progressively inconsistent dynamics.

---

## 7. Reproducibility and numerical limits

### Dataset

The repository is operationally standalone for Model C training and evaluation:

- 940 training, 30 validation, and 30 test converted trajectories are under
  `data/primary/`;
- all 1,000 NPZ files are versioned through Git LFS;
- the frozen manifest and per-case metadata are normal Git objects; and
- parameter, split, and EPOCH seeds are pinned.

Dataset generation used:

- PCG64 parameter seed `250300274`;
- PCG64 split seed `14941475`;
- EPOCH seed `8000000 + case index`; and
- patched EPOCH v4.19.5 commit
  `1d046504d4c2c2f4d24528656ca47635ef29766f`.

The original bulk SDF output was retired. Exact regeneration requires the same
patched simulator and pinned build/runtime, not only the seeds. The repository
contains the converted trajectories required by Model C, not the full EPOCH
build system.

### Fresh-rollout numerical reproduction

Phase 2 recomputed all 30 trajectories from the canonical checkpoint. Chaotic
autoregressive amplification means the fresh CUDA rollout is not bitwise
identical to the training-time frozen validation. Relative to the frozen
records:

- median position MSE changed from 1,309.642 to 1,334.593 km²;
- median absolute per-case position difference was 30.126 km²;
- predicted stability agreed for 29/30 cases; and
- predicted dominant mode agreed for 29/30 cases.

The selection policy therefore uses only frozen step-50,000 records, while
figure annotations use metrics recomputed from the exact trajectories shown.
The separation is explicit in
[`rollout-reproduction.json`](figures/phase2/rollout-reproduction.json).

This variation does not affect the project-level conclusion: both records show
strong instability learning and failed conservation.

---

## 8. Engineering state

The extracted repository contains:

- the exact Model C v2.1 architecture and training/evaluation implementation;
- deterministic checkpoint and prefetch handling;
- all four retained checkpoints and complete training logs;
- the converted dataset through Git LFS;
- machine-readable validation, gate, optimization, and visualization records;
- Phase 1 aggregate/training figures;
- Phase 2 cached-rollout figures; and
- 28 passing tests.

The accepted optimization is one-worker deterministic prefetch:

| Variant | Throughput | Relative gain | Decision |
|---|---:|---:|---|
| Eager | 0.338 updates/s | reference | Baseline |
| Eager + prefetch | 0.415 updates/s | +22.9% | Accepted |
| Dynamic compile | 0.537 updates/s | +59.0% | Rejected: output-equivalence threshold exceeded |

![Optimization evidence](figures/phase1/optimization-efficiency.png)

The training run is inactive and safely resumable from the 50,000-step
milestone. The raw Phase 2 rollout cache is intentionally not committed; it can
be regenerated from the LFS dataset and canonical checkpoint. Compact derived
data and all rendered figures are committed.

Machine-readable evidence:

- [`training.jsonl`](runs/v2.1/ladder-seed-250300275/training.jsonl): all
  50,000 optimization updates and 100 teacher-forced validations;
- [`validation-step-*.json`](runs/v2.1/ladder-seed-250300275/): all 30
  per-case records at each retained milestone;
- [`assessment.json`](runs/v2.1/assessment.json): cross-milestone gate summary;
- [`continuation-decision-step-*.json`](runs/v2.1/): frozen continuation
  decisions;
- [`optimization/`](runs/v2.1/optimization/): equivalence and performance
  measurements;
- [`figures/phase1/manifest.json`](figures/phase1/manifest.json): Phase 1
  sources and outputs; and
- [`figures/phase2/manifest.json`](figures/phase2/manifest.json): Phase 2
  sources, cache semantics, selection policy, and outputs.

---

## 9. Project decision and next actions

### Completed

- Model C v2.1 was trained through 50,000 steps.
- Full deterministic development validation was run at four milestones.
- The canonical checkpoint, training log, and all decisions were preserved.
- Training and aggregate validation were visualized in Phase 1.
- All 30 final-checkpoint rollouts were cached and analyzed in Phase 2.
- Representative phase space, field, density, modes, energy, velocity, and
  horizon-error behavior were visually inspected.
- The dataset and repository were made independently runnable and pushed.

### Deferred because the expected information gain is low

- Four-checkpoint qualitative comparison figures;
- animations;
- an interactive HTML validation atlas; and
- additional presentation-only visualizations.

These remain useful for communication products, but they are unlikely to
change checkpoint qualification or the scientific diagnosis.

### Recommended scientific options

1. **Freeze and report the qualified negative result.** Model C learned useful
   instability dynamics but failed the conservation gate. This is the lowest-
   risk current action.
2. **If development continues, test one explicit conservation hypothesis.** A
   new loss or architecture must couple particle and field energy exchange or
   enforce the invariant directly. Evaluate it prospectively under the same
   teacher, rollout, mode, stability, position, and energy gates.
3. **Do not spend the 200,000-step rung merely to obtain a smoother version of
   the same result.** Resume only if the purpose is to test whether the observed
   10,000→50,000 energy improvement continues enough to cross the frozen gate,
   with the understanding that the existing objective provides no guarantee.
4. **Keep the blind test panel untouched.** It becomes eligible only after a
   development configuration passes every frozen gate and is frozen across
   code, checkpoint rule, and seeds.

### Bottom line

Model C v2.1 succeeded as a learned instability model and failed as a
conservative simulator. Phases 1 and 2 now provide enough quantitative and
visual evidence to support that conclusion. Further visualization has
diminishing returns; further modeling work should target conservation rather
than presentation.
