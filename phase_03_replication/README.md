# Phase 03 — Model replication

## Purpose
Reproduce the paper-associated human likelihoods with the original fitted parameters, in SR → MB → MF order, before fitting or modifying SR.

## Input
Original trajectories, maze layouts, `Modelling/*/human_params.mat`, SR `train_T.mat`, MF `PreQ.mat`, and `Analyses/Humans/likelihoods_individuals.mat` from the verified v1 archive.

## Methods
All models use inverse-temperature-one softmax over legal neighboring states, preserve learned representations across trials and maze changes, reset only between participants, and stop scoring at the first transition into state 34. Every trial, including failures, is retained. An initial zero log probability is included as in the stored cells.

- **SR:** `M0 = (I − γT)^−1`, reward at state 34; `M[s,:] += α (e_s + γ M[next,:] − M[s,:])`. Fixed reward makes the goal column a sufficient statistic; the implementation is tested against the full matrix. No trace appears in `SR_lik.m`. `SoftmaxLike.m` in the release omits assignment of its action output; Python uses the uniquely observed legal action, as required to reproduce the stored probabilities. Original files are untouched.
- **MB:** initialize an empty belief map, observe the current cell and its four neighbors before each choice, and carry beliefs across mazes. Candidate values are `γ^d`, with **d counting path nodes** from candidate to goal; direct goal value is 1. The original unreachable-path return of 1 is preserved here. The binary belief map makes the original Bernoulli sampling deterministic. BFS computes the identical four-neighbor path distance.
- **MF:** initialize `Q = γ^PreQ` (NaNs replaced by zero). Policy uses the maximum Q over **all four actions at each candidate next state**, not the current-state action values. The update uses reward plus discounted maximum next-state Q, including unavailable action entries, as the original does.

`SR_TD.m` is a separate behavioral simulator: epsilon-greedy exploration decreases from .10 to .01, TD traces use λ=.5, and prior-maze human replay initializes each simulated maze. Phase 04 uses the likelihood-consistent softmax TD(0) model with online simulated carry-over; it does not claim to reproduce that distinct published simulation procedure. The separate [Phase 3.5 behavior replication](../phase_03_5_behavior_replication/README.md) now validates that original simulator. Phase 05 additionally requires original behavior validation and a compatible memory extension; recovery and behavior validation remain separate.

## Outputs
`results/{sr,mb,mf}_likelihood.csv`: participant totals plus TOTAL; `results/*_trial_likelihood.csv`: all 4,500 trial comparisons per model; `results/validation.json`: machine-readable gates. Figure: `figures/model_replication.png`.

## Validation
**PASS**. No human refitting. Each model was compared against all stored action probabilities and trial totals. Prespecified numerical tolerances: total absolute difference < 0.001, per-trial and per-action absolute difference < 0.0001. Small nonzero differences are retained in the CSVs rather than described as bit-identical. MATLAB/Octave is unavailable; the independent oracle is the original stored MATLAB output.

| Model | Original LL | Python LL | Difference |
|---|---:|---:|---:|
| SR | -83151.16447658 | -83151.16444458 | 0.00003200 |
| MB | -83733.60361680 | -83733.60361680 | 0.00000000 |
| MF | -85081.54189215 | -85081.54189214 | 0.00000000 |

Ranking: SR > MB > MF. Each model scores 75,554 actions. Unit tests separately check full-matrix SR equivalence, MF update/policy details, and MB visibility/path conventions.

## Next step
Run Phase 3.5 original behavior simulation replication independently of likelihood-consistent parameter recovery in Phase 04. Memory decay requires a validated behavioral baseline and an explicitly implemented extension; successful likelihood replication alone is insufficient.
