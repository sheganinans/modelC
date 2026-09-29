# Model C v2.1 Visualization Plan

## Objective

The visual narrative should represent the 50,000-step Model C result accurately:

- Excellent one-step acceleration and field prediction
- Strong reproduction of instability, growth rate, and dominant mode
- Reasonable long-rollout position accuracy
- Clear failure to conserve total energy at the required level

The figures should show both the model's scientific value and its limitation. Aggregate metrics should be accompanied by case-level dynamics, and representative cases must be selected algorithmically rather than visually.

## Available evidence

The existing artifact bundle supports two classes of figures.

### Artifact-only figures

These require no model inference:

- Per-step training losses from `runs/v2.1/ladder-seed-250300275/training.jsonl`
- Teacher-forced validation dynamics recorded every 500 steps
- Full-rollout validation at 500, 2,000, 10,000, and 50,000 steps
- Per-case metrics for all 30 validation trajectories
- Training throughput and optimization-profile results
- Gate decisions and continuation records

### Figures requiring rollout generation

The validation records contain metrics rather than complete predicted trajectories. The following require inference from the frozen checkpoints against the converted validation data:

- Phase-space snapshots
- Electric-field and density spacetime plots
- Fourier-mode evolution
- Particle, field, and total-energy histories
- Velocity-distribution evolution
- Horizon-dependent errors
- Animations and the all-case atlas

No retraining is required. Generated rollouts should be cached as compressed arrays so every later figure uses the same predictions.

---

## 1. Training dynamics

### 1.1 Per-step acceleration and field loss

Produce two stacked panels:

1. Acceleration loss
2. Field loss

Design:

- Plot all 50,000 raw updates in low-opacity gray
- Overlay a rolling median
- Add a rolling 10th–90th percentile band
- Use a logarithmic vertical axis
- Mark 500, 2,000, 10,000, and 50,000 steps
- Produce a separate wall-clock version rather than adding a secondary axis

Acceleration and field loss should remain separate. Their scales and physical meanings differ, so a summed loss curve would obscure which prediction target is improving.

### 1.2 Teacher-forced validation trajectory

Teacher-forced validation was recorded every 500 steps. Plot:

- Acceleration MSE divided by acceleration persistence MSE
- Field MSE divided by field persistence MSE
- A horizontal persistence reference at `1.0`
- Logarithmic step and error-ratio axes

The final values are:

- Acceleration MSE / persistence: `0.0006605740`
- Field MSE / persistence: `0.0954519690`

A companion panel may show the raw normalized MSE values.

### 1.3 Full-rollout budget ladder

Use small multiples for the four full validations:

- 500 steps
- 2,000 steps
- 10,000 steps
- 50,000 steps

Plot:

- Periodic position MSE
- Unstable growth-rate relative error
- Stability classification accuracy
- Exact and adjacent dominant-mode accuracy
- Energy-drift magnitude ratio

Each panel should show its corresponding gate threshold. Avoid combining incompatible units on one axis, and do not use a radar chart.

The figure should expose the central training result:

- Position and growth accuracy improve substantially
- Exact dominant-mode accuracy reaches `76.67%`
- Adjacent-mode accuracy reaches `90.00%`
- Median unstable growth error reaches `1.91%`
- Energy improves from `697.20×` at 10,000 steps to `75.39×` at 50,000 steps but still misses the `10×` gate

### 1.4 Qualitative checkpoint progression

Run the same fixed validation case through all retained checkpoints:

```text
500 → 2,000 → 10,000 → 50,000 → EPOCH
```

Candidate rows:

- Electric-field spacetime
- Phase-space density near saturation
- Dominant-mode amplitudes
- Total-energy drift

This figure connects scalar training improvements with the emergence of physically correct behavior.

### 1.5 Training efficiency

Create an engineering figure from the frozen optimization records:

| Variant | Updates/s | Relative gain | Status |
|---|---:|---:|---|
| Eager | 0.3379 | — | Reference |
| Eager + one prefetch worker | 0.4154 | 22.94% | Selected |
| Dynamic compilation | 0.5373 | 59.02% | Rejected for equivalence |

Add a stacked stage-time bar for the selected configuration:

- Backward: `66.86%`
- Forward: `32.91%`
- Optimizer, transfer, preparation, and prefetch wait: collectively below 1%

This belongs in an appendix or engineering report rather than the main scientific narrative.

---

## 2. Aggregate 50,000-step validation behavior

### 2.1 Growth-rate parity

For EPOCH-unstable cases:

- Horizontal axis: EPOCH fitted growth rate
- Vertical axis: Model C fitted growth rate
- Diagonal reference at equal growth rate
- Error bars from fitted standard errors
- Color by dominant-mode correctness
- Label the largest residuals

Add a residual panel for

$$
\frac{\gamma_{\mathrm{Model\ C}}-\gamma_{\mathrm{EPOCH}}}
{\gamma_{\mathrm{EPOCH}}}.
$$

The median unstable-case relative error at 50,000 steps is `0.0190674`.

### 2.2 Dominant-mode reproduction

Produce:

1. Predicted-versus-EPOCH mode matrix
2. Per-case mode-error strip showing $\Delta m$
3. Histogram or ECDF of $|\Delta m|$

Annotate:

- Exact mode: `23/30`
- Exact or adjacent mode: `27/30`
- Exact-mode chance baseline: `1/30`

The discrete mode matrix is more informative than a single accuracy bar.

### 2.3 Stability confusion matrix

Plot a $2\times2$ count matrix:

- EPOCH stable / unstable
- Model C stable / unstable

Annotate the observed `29/30` accuracy and the `70%` majority-class baseline. Show integer counts rather than percentages alone.

### 2.4 Case-level error distributions

Use ECDFs or compact raincloud plots for:

- Periodic position MSE
- Growth-rate relative error
- Velocity RMSE
- Final velocity Wasserstein distance
- Electric-field NRMSE
- Translation-aligned field NRMSE
- Density NRMSE
- Field-spectrum NRMSE
- Density-spectrum NRMSE
- Absolute total-energy drift

ECDFs are preferable to summary bars because the validation split contains only 30 cases and tail behavior matters.

### 2.5 Raw versus translation-aligned field error

Scatter:

- Horizontal axis: raw electric-field NRMSE
- Vertical axis: translation-aligned field NRMSE
- Diagonal equal-error reference
- Color by dominant-mode correctness
- Marker shape for stable versus unstable cases

This separates shape and amplitude error from periodic phase error. Raw and translation-aligned metrics must remain clearly labeled.

### 2.6 Error-correlation matrix

Compute a Spearman correlation matrix over:

- Position error
- Growth error
- Raw field error
- Translation-aligned field error
- Field-spectrum error
- Density-spectrum error
- Velocity error
- Energy drift
- Absolute mode error

This should test whether energy drift is simply associated with generally poor rollouts or is comparatively independent of mode and growth accuracy.

### 2.7 Parameter-space error atlas

Load the following case metadata from the validation trajectories:

- Temperature
- Drift momentum or drift velocity
- Beam density
- Box length
- Theoretical dominant mode
- Theoretical growth rate

Use small-multiple parameter-space panels colored by:

- Position error
- Growth error
- Mode correctness
- Energy drift

This can expose failure clusters associated with weak instability, high temperature, particular mode numbers, or specific drift/box-length combinations.

---

## 3. Energy-conservation failure

Energy conservation should receive a dedicated figure rather than a footnote.

### 3.1 Energy-drift parity

Create a log-log scatter:

- Horizontal axis: $|\Delta E/E|$ from EPOCH
- Vertical axis: $|\Delta E/E|$ from Model C
- Equal-drift diagonal
- Reference lines at `10×`, `100×`, and other useful ratios
- Stable and unstable cases represented by different markers

At 50,000 steps:

- Median absolute EPOCH total-energy drift: `0.0005631853`
- Median absolute Model C total-energy drift: `0.04245985`
- Median drift-magnitude ratio: `75.3923×`

### 3.2 Energy evolution through time

For a deterministic set of validation cases, plot:

- Particle kinetic energy
- Field energy
- Total energy
- EPOCH and Model C
- Each quantity normalized to initial total energy

Recommended case set:

1. Median unstable case
2. Median stable case
3. Largest Model C energy drift
4. Smallest Model-C-to-EPOCH energy-drift discrepancy

Use separate panels or line styles so cancellation between particle and field energy remains visible.

### 3.3 Energy error versus otherwise-good physics

Scatter energy drift against:

- Growth error
- Position error
- Mode correctness
- Field-spectrum error

Cases with accurate mode and growth reproduction but poor energy conservation are scientifically important. They demonstrate that correct macroscopic instability behavior does not imply a conservative learned dynamical system.

---

## 4. Representative rollout visualizations

Representative cases must be selected before viewing the rendered figures. Record the selection metric and case identifiers in figure metadata.

### 4.1 Phase-space snapshots

For each selected case, show EPOCH and Model C at:

1. End of the eight-snapshot initialization window
2. Linear-growth phase
3. Near saturation
4. Final time

Use a fixed position–velocity grid and common logarithmic density normalization.

Suggested layout:

```text
           Initial     Growth      Saturation      Final
EPOCH
Model C
Residual
```

Inspect:

- Beam deformation
- Trapping vortices
- Phase-space filamentation
- Heating
- Excessive numerical diffusion

### 4.2 Electric-field spacetime

Produce three aligned panels:

1. EPOCH $E(x,t)$
2. Model C $E(x,t)$
3. Residual $E_{\mathrm{Model\ C}}-E_{\mathrm{EPOCH}}$

Requirements:

- Identical color limits for truth and prediction
- Symmetric residual color scale
- Marker for the end of the teacher-provided initialization history
- Fitted linear-growth interval
- EPOCH and predicted saturation times

### 4.3 Density spacetime

Use the same triptych for deposited electron density:

1. EPOCH density
2. Model C density
3. Residual density

This should expose periodic phase errors, mode merging, and diffusion that scalar NRMSE cannot identify.

### 4.4 Fourier-mode evolution

Plot either:

- Mode-versus-time spectrograms for EPOCH and Model C, or
- Time histories of the dominant few electric-field modes

Mark the fitted growth interval. This figure should directly connect the rollout to the strong dominant-mode and growth-rate metrics.

### 4.5 Velocity-distribution evolution

At several physical times, plot:

- EPOCH velocity PDF
- Model C velocity PDF
- Difference between the distributions
- Optional cumulative distributions

Report final Wasserstein distance in the panel annotation.

### 4.6 Horizon-error growth

For each forecast horizon after the initialization window, aggregate over all 30 cases:

- Position error
- Field error
- Density error
- Velocity-distribution error

Show the median and 10th–90th percentile interval. This bridges the excellent one-step teacher-forced result and the weaker autoregressive behavior.

---

## 5. Teacher-forced prediction anatomy

These require only one forward pass over fixed validation examples.

### 5.1 Acceleration calibration

Create a hexbin over all validation particles at a fixed end index:

- True normalized acceleration
- Predicted normalized acceleration
- Equal-prediction diagonal
- Binned conditional mean
- Residual versus target magnitude

Thirty validation cases provide approximately 96,000 particle predictions, so a hexbin is preferable to a scatter plot.

### 5.2 Field calibration

Create the equivalent plot over all field-grid nodes:

- True next field
- Model C next field
- Persistence prediction
- Model residual versus persistence residual

This makes the final field MSE ratio of `0.09545` visually interpretable.

### 5.3 Field error by spatial frequency

Compute and aggregate

$$
|\widehat E_{\mathrm{pred}}(k)-\widehat E_{\mathrm{true}}(k)|.
$$

This should reveal whether Model C is accurate on the dominant low modes but weak on fine-scale structure.

### 5.4 Error by target magnitude and particle state

Plot binned MAE or RMSE against:

- Absolute target acceleration
- Absolute target electric field
- Particle velocity
- Particle weight

This can detect regression to the mean or weakness on rare high-magnitude events.

---

## 6. Model and graph visualizations

### 6.1 Model C architecture schematic

Show:

- 3,200 particle nodes
- 400 field-grid nodes
- Periodic radius graph
- 18 node features
- 2 edge features
- Node and edge encoders
- 11 independent interaction blocks
- Two output channels
- Autoregressive kick/drift feedback

The schematic should emphasize that Model C directly predicts normalized particle acceleration and the next normalized electric field.

### 6.2 Example graph neighborhood

Display a local periodic spatial slice containing:

- Particle nodes
- Field nodes
- Radius-based edges
- Edges crossing the periodic boundary
- Radius cutoff
- 128-neighbor cap

This is useful for explaining the inductive bias but is supplementary to the physics figures.

### 6.3 Graph statistics

Across representative validation cases, plot:

- Neighbor-count distribution
- Edge-distance distribution
- Particle-to-particle edge fraction
- Particle-to-field edge fraction
- Field-to-particle edge fraction
- Field-to-field edge fraction

### 6.4 Lower-priority interpretability experiments

Possible but not initially recommended:

- Layer-wise latent PCA
- UMAP embeddings
- Input-gradient sensitivity maps
- Per-layer activation norms

These may be visually appealing but are harder to interpret physically and easier to overclaim.

---

## 7. Animation

Produce one polished unstable-case animation and one stable control.

Suggested layout:

```text
┌──────────────────────┬──────────────────────┐
│ EPOCH phase space    │ Model C phase space  │
├──────────────────────┼──────────────────────┤
│ EPOCH field/density  │ Model C field/density│
├──────────────────────┼──────────────────────┤
│ Mode amplitudes      │ Total-energy drift   │
└──────────────────────┴──────────────────────┘
```

Requirements:

- Fixed axes and color scales throughout
- Physical time rather than frame number
- Initialization boundary marked
- Current dominant mode displayed
- Current total-energy drift displayed
- MP4 as the primary artifact
- Small GIF only as an optional preview

---

## 8. All-case validation atlas

Build a static HTML case browser after the core figures establish common visual conventions.

For each of the 30 validation cases, include:

- Physical parameters
- Summary metrics
- Electric-field spacetime triptych
- Phase-space snapshots
- Mode-amplitude comparison
- Energy history
- Final velocity distribution
- Links to cached rollout arrays

Support sorting or filtering by:

- Stable versus unstable
- Mode correctness
- Position error
- Growth error
- Energy drift

This is more useful for research inspection than manually opening dozens of independent image files.

---

## 9. Case-selection policy

Avoid selecting cases based on which rendered plots look best. Define selections from scalar metrics first.

Recommended deterministic set:

1. Median-position-error unstable case
2. Median-position-error stable case
3. Median unstable growth-error case
4. Largest position-error case
5. Largest energy-drift case
6. A dominant-mode miss with the smallest position error
7. A dominant-mode miss with the largest position error

The same case set should be reused across static figures and animations where practical.

An all-case montage or atlas should accompany any small representative set.

---

## 10. Visual conventions

Use consistent semantics across every figure:

- EPOCH: black or dark gray
- Model C: blue
- Residual/error: magenta or orange
- Stable cases: circles
- Unstable cases: triangles
- Correct dominant mode: filled marker
- Incorrect dominant mode: open marker

Additional rules:

- Use physical time and units
- Mark the eight-snapshot initialization boundary
- Use identical truth/prediction axes and color limits
- Use symmetric residual scales where appropriate
- Bootstrap uncertainty across cases, not across correlated time points
- Keep raw and translation-aligned field errors visibly distinct
- Prefer distributions and individual points over aggregate bars
- Do not overlay all 3,200 particle trajectories
- Do not use dual vertical axes or radar charts

---

## 11. Recommended first deliverables

### 11.1 `training-dynamics.png`

Four panels:

1. Per-step acceleration and field losses
2. Teacher-forced persistence ratios
3. Four-point rollout budget ladder
4. Wall-clock throughput and optimization summary

### 11.2 `validation-overview.png`

Four panels:

1. Growth-rate parity and residual
2. Dominant-mode matrix
3. Stability confusion matrix
4. Case-level error distributions

### 11.3 `energy-failure.png`

Panels:

1. All-case energy-drift parity
2. Energy histories for four deterministically selected cases
3. Energy drift versus growth error
4. Energy drift versus position error

### 11.4 `checkpoint-progression.png`

For one fixed unstable case:

- 500-step checkpoint
- 2,000-step checkpoint
- 10,000-step checkpoint
- 50,000-step checkpoint
- EPOCH reference

Include field spacetime, phase space, and Fourier-mode evolution.

### 11.5 `representative-rollouts.pdf`

Include:

- Median stable case
- Median unstable case
- Largest position-error case
- Largest energy-drift case
- Representative dominant-mode miss

### 11.6 `unstable-rollout.mp4`

Side-by-side phase space, electric field, mode amplitudes, and energy drift.

### 11.7 `validation-atlas.html`

Interactive or static-browser presentation of all 30 validation cases.

---

## 12. Implementation sequence

### Phase 1: artifact-only figures — complete

- [x] Parse the 50,000-step training log once into compact tabular data
- [x] Generate per-step training curves
- [x] Generate teacher-forced validation curves
- [x] Generate the four-point rollout ladder
- [x] Generate aggregate 50,000-step parity, confusion, and distribution plots
- [x] Generate the optimization-efficiency appendix

Outputs are committed under `figures/phase1/`. Regenerate them with:

```bash
uv run modelc-figures --run-root runs/v2.1 --output-directory figures/phase1
```

### Phase 2: cached inference products — complete

- [x] Run the final checkpoint on all 30 validation trajectories
- [x] Cache complete predicted positions and electric fields
- [x] Derive density, velocity, energy, and Fourier-mode products from the cache
- [x] Freeze deterministic representative-case selection
- [x] Generate case-level static figures and an all-case field atlas

The raw rollout cache is local and ignored by Git. Regenerate the committed
figures with:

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

`selection.json` is derived only from the frozen step-50,000 records, before
rendering. Fresh CUDA rollout metrics and their differences from the frozen
records are retained separately in `rollout-reproduction.json`; plot
annotations refer to the fresh cache that produced the plotted trajectories.

### Phase 3: checkpoint comparison

1. Run the four retained checkpoints on the fixed comparison cases
2. Cache each rollout
3. Generate qualitative checkpoint-progression figures

### Phase 4: presentation products

1. Produce unstable and stable animations
2. Produce the all-case HTML atlas
3. Export publication-quality PDF/SVG versions of the core static figures

The first three recommended figures should establish the scientific conclusion before more decorative or exploratory views are added: **Model C learned the instability remarkably well and continued improving through 50,000 steps, but it did not become a conservative long-horizon dynamical system.**
