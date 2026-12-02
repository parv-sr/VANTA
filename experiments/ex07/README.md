# Experiment 7 — Compositional depth pilot

**Status: proposed protocol; no benchmark results yet.**

Question: does composing RN feature-interaction blocks improve regression, and does an explicit inter-block activation add a benefit beyond composition itself?

| ID | Depth | Width | Inter-block map |
|---|---:|---:|---|
| rn1 | 1 | 24 | none |
| rn4_identity | 4 | 24 | identity |
| rn4_swish | 4 | 24 | fixed elementwise SiLU (Swish) |

First block is exactly RN (including vector/scalar category embeddings).
After each non-final block, the feature-space representation z is either
passed unchanged or mapped through Swish(z) = z * sigmoid(z). The next block
projects these contextual scalars, independently per feature, into new Q/K.
All blocks use smooth RN normalization, sqrt(F) scaling, a learned scalar
residual gate initialized to 0.1, and associative Q(K^T v). No softmax,
dense F-by-F matrix, extra value MLP, or intermediate scalar readout.
Only the final block feeds a single affine head. Parameters are not shared.

The identity-map stack is NOT a linear model: the RN operator is nonlinear.
Both four-block models have identical parameter counts and initialization.
The one-block baseline shares the initial first block and readout parameters
and minibatch ordering. Depth increases parameter count by 3*(4Fd+1); this
is a fixed-width pilot, not a parameter-matched or compute-matched study.
Swish is direct, not residual, and has no parameters. This is an inter-block
map, not the separate RNX value-map hypothesis. Existing RNX-GELU2 is unchanged.

Default panel: diamonds, ames, california, wine_white, bike_hourly, concrete
(same six as EX06). Three paired split seeds 901,902,903, init seeds 1901,1902,1903:
54 fits. Reuse EX06 train-only preprocessing and split policies including
disjoint identical-predictor wine groups. No hyperparameter search.
300 epochs max, patience 80, evaluate every 5 epochs, batch 128, AdamW
lr 0.001, weight decay 0.0001, grad clipping 1. Validation NRMSE selects
checkpoints, then evaluate test data. Same budget for all. Shorter than EX06;
a negative result may reflect optimization or the pilot budget.

From repository root:
```bash
uv run python experiments/ex07/run_experiment.py --dry-run
uv run python experiments/ex07/run_experiment.py --device cuda
```

Optional: --datasets concrete wine_white, --datasets all, --data-root PATH,
--output PATH, --width, --epochs. Use a new output directory for changed
settings. CUDA explicitly requested will fail rather than fall back silently.

Outputs in experiments/ex07/results/: manifest.json (source hashes, data
provenance, split indices, settings and errors), results.csv (per-fit
metrics, parameters and runtime), learning_curves.csv, summary.csv (per-model
mean/SD and all three paired contrasts). Interrupted completed fits resume
with matching provenance. No checkpoints or individual predictions saved.
RMSE deltas candidate minus reference; negative favors candidate.
Three paired seeds are descriptive, not strong significance evidence.
A benchmark gain cannot prove higher-order expressivity on its own.

Tests:
```bash
uv run --with pytest python -m pytest tests/test_ex07.py -q
```
