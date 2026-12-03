# Experiment 7.1 — Compositional expressivity on continuous product targets

**Protocol only; no scientific results yet.** Test whether depth alone can learn
irreducible higher-order interactions. Reuses the existing VANTA-RD v0.1 model
without changing its parameters, equations, or identity inter-block maps.

## Fixed design

Eight independently uniform [-1,1] predictors; target `prod(sqrt(3)*x_i)` over
the first k coordinates for k in {2,3,4,6,8}. This product has population mean zero
and variance one. Remaining inputs are distractors. Common predictor draws for
all orders/models per seed; independent train/validation/test rows (8192/2048/16384).
Train-only standardization of predictors and targets; metrics back in population-
normalized target units. Seeds 971,972,973; initialization/shuffle seeds +1000.

| Model | Depth | Width | Trainable parameters (F=8) |
|---|---:|---:|---:|
| rn1 | 1 | 24 | 778 |
| rn1_wide | 1 | 96 | 3082 |
| rd2 | 2 | 24 | 1547 |
| rd4 | 4 | 24 | 3085 |
| rd8 | 8 | 24 | 6161 |

75 fits. No Swish, GELU2, nonlinear head or hyperparameter selection. AdamW
lr .001, weight decay .0001, batch 512, gradient norm clipping at 1, 300 epochs,
patience 80, evaluate every 5 epochs (also epoch 1 and last epoch). Validation
RMSE selects checkpoints; test only after selection. RN1-wide is within three
parameters of RD4. For k>=3 the population-optimal predictor within the pairwise
function class is zero by independence and centering; population R2 ceiling 0.
Finite held-out R2 can fluctuate around zero. Positive test R2 reproducibly beyond
that baseline supports learned higher-order dependence, but does not prove exact
representation or an architectural depth bound. Failure to fit is not proof of
non-representability. Target projection E[pred*y]/E[y^2] is an empirical measure of
alignment with the known product; exact recovery would yield 1 and R2=1.

## Execution backend

Default CUDA: one partition at a time in device memory (FP32 x,y, empty int64
categorical tensor), device-side seeded randperm/gather, no DataLoader or per-batch
host data transfers. All rows including partial batches are used. Torch.compile
(Inductor, default mode, fullgraph=True) compiles loss/forward and AOTAutograd
backward; fused AdamW. FP32, TF32 off, deterministic algorithms requested. No
explicit CUDA Graphs, custom kernels, AMP, or altered aggregation. Fail fast on
compiler errors or nonfinite loss/gradient; one combined host finite check per
step remains deliberately. CPU checkpoint snapshots only for validation-selected
weights. Evaluation is eager and batched on-device; only metrics copied to host.
Model-outer loop promotes compiler cache reuse; no simultaneous training fits.

Run from repo root on CAI:

```bash
uv run python experiments/ex07_1/run_experiment.py --dry-run
uv run python experiments/ex07_1/run_experiment.py --device cuda --check-backend
uv run python experiments/ex07_1/run_experiment.py --device cuda
```

The backend check compares compiled predictions, loss, clipped gradients, gradient
norm and parameters against eager standard AdamW over three common updates per
model (rtol=2e-4, atol=2e-5). It is a short smoke check, not proof of long-run
bitwise equivalence. An optional small CUDA pilot uses a separate output directory:

```bash
uv run python experiments/ex07_1/run_experiment.py --device cuda --orders 2 3 --seeds 971 --models rn1 rd4 --epochs 5 --output experiments/ex07/results/synthetic_smoke
```

For a like-for-like execution timing reference, repeat the same settings with
`--backend eager --optimizer standard` and a different output directory. CPU
smoke tests: `uv run --with pytest python -m pytest tests/test_ex07_1.py -q`.
CPU runner requires `--device cpu --backend eager --optimizer standard`.

## Outputs

`experiments/ex07/results/synthetic_7_1/`: manifest.json (settings, versions,
source and data hashes, training scalers, errors), results.csv, learning_curves.csv,
summary.csv, paired.csv, and completed/ atomic per-fit JSON resume records. No
weights or predictions persisted. Identical settings and provenance required for
resume; incomplete fits restart, completed fits skip. Aggregates regenerated from
per-fit JSON. A directory lock prevents concurrent writers. Results include first
step latency (including any cold compile), total fit time, training/evaluation
seconds, throughput excluding first step, device dataset bytes and peak CUDA
allocated/reserved memory. First step is not a pure compiler-time measurement;
subsequent recompilation cost remains in reported training time. Compare end-to-end
fit time as well as warmed step rate, not only steady throughput. CPU reference
and compiled CUDA use different device RNG implementations; backend comparisons
must use the same device and seeds.
